// Name:
// Optimizing nBody GPU code (round 2, version 5: autotuned, multi-GPU, single and dual GPU persistent kernels).
// nvcc jacobhwV2.cu -o temp -lglut -lm -lGLU -lGL

/*
 What to do:
 This is some lean n-body code that runs on the GPU for any number of bodies (within reason). Take this code and make it 
 run as fast as possible using any tricks you know or can find (Like using NVIDIA Nsight Systems). Keep the same general 
 format so we can time it and compare it with others' code. This will be a competition.
 
 N will be a power of 2 and 256 < N < 262,144. The code checks this in main.

 Note: The code takes two arguments as inputs:
 1. The number of bodies to simulate.
 2. Whether to draw sub-arrangements of the bodies during the simulation (1), or only the first and last arrangements (0).
*/

/*
 Explain what you did to fix the code:
 1. One fused kernel per time step: force + velocity + position update. No force array, one launch per step.
    Positions are double buffered so a thread can move its own body as soon as its force is done.
 2. Position and mass packed into a float4. One 128-bit broadcast shared-memory load per interaction.
 3. Cheap math: one hardware rsqrt (inline PTX) and a few multiplies/FMAs. Every mass is 1.0 and G == H, so the force
    law collapses to G*m_i*(1/d^3 - 1/d^5) (FAST_UNIT_FORCE). The i != j test is gone: a tiny SOFTENING constant is folded
    into the d^2 FMA chain so the self term is finite and multiplies dx = dy = dz = 0.
 4. Fully unrolled inner loop (compile-time block size), double-buffered shared tiles with the next tile prefetched into
    registers, one __syncthreads() per tile.
 5. Register blocking (ITEMS = 1, 2 or 4 bodies per thread) and, for small N, j-splitting (blockDim.y groups that each
    handle a slice of the source bodies and are summed at the end of the kernel).
 6. AUTOTUNER: in setup() (not timed) every sensible (block size, items, split) combination is timed on the actual GPU and
    the fastest is kept. It also times every execution mode below end to end and uses the fastest.
 7. Mode 1: one GPU, the time loop replayed as CUDA graphs (GRAPH_STEPS steps per launch).
 8. Mode 2: two GPUs. Each GPU computes and moves half of the bodies, the halves are swapped with cudaMemcpyPeerAsync
    and ordered with events.
 9. Mode 3: two GPUs, PERSISTENT kernel. One kernel per GPU runs many time steps with no CPU involvement. Each GPU writes
    its half of the new positions straight into both GPUs' buffers over PCIe (peer-to-peer stores, overlapped with the
    compute), and the two GPUs synchronize with counters/flags in device memory instead of events and API calls. The run is
    cut into chunks of about 200 ms so a kernel never runs long enough to trip a display watchdog, and every spin loop
    has a time limit that aborts instead of hanging.
 10. Mode 4: ONE GPU, PERSISTENT kernel (built for small N such as 1024). At small N a time step is only a few
    microseconds of math, so the gap between kernel launches is a big part of the run. Here one cooperative launch
    runs every time step, and the blocks wait for each other between steps with an atomic counter in GPU memory
    (a grid barrier) instead of the kernel ending and a new one starting. The block shape for this mode is tuned by
    timing the persistent kernel itself, since the number of blocks changes the cost of the barrier.
    Mode 4 has its own kernel (persist1Kernel) built to make the time between steps as short as possible: each block
    keeps its own bodies' positions and velocities in registers for the whole run (they are never reloaded), every
    thread sums the split partial forces itself (so all 1024 threads share the work and no extra pass is needed),
    and there is one memory fence per block per step instead of one per thread. PROFILE_PHASES 1 prints how many
    clock cycles each part of a step takes, to see where the remaining time goes.
 11. Kernels are warmed up (module load / JIT) in setup(), outside the timed region.
 12. Drawing path: sphere compiled once into a display list, pinned host memory, and the device->host copy of a frame is
    overlapped with the next DRAW_RATE+1 steps of GPU work. (Drawing uses mode 1 or 2.)
 13. Same initial conditions, same number of time steps, same half step at t = 0 as the original code.
*/

// Include files
#include <GL/glut.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

// Defines
#define PI 3.14159265359
#define DRAW_RATE 10

// This is to create a Lennard-Jones type function G/(r^p) - H(r^q). (p < q) p has to be less than q.
// In this code we will keep it a p = 2 and q = 4 problem. The diameter of a body is found using the general
// case so it will be more robust but in the code leaving it as a set 2, 4 problem make the coding much easier.
#define G 10.0f
#define H 10.0f
#define LJP  2.0
#define LJQ  4.0

#define DT 0.0001
#define RUN_TIME 1.0

// Tuning knobs.
#define GRAPH_STEPS 100             // Time steps per CUDA graph launch (must be even).
#define SOFTENING 1.0e-8f           // Added to d^2 so the self interaction is finite (it multiplies dx = 0).
#define FAST_UNIT_FORCE 1           // Valid because every mass is 1.0 and G == H. Set to 0 for the general formula.
#define DUAL_GPU_MARGIN 0.95f       // A 2 GPU mode must be at least this much faster (time ratio) than 1 GPU to be used.
#define ENABLE_PERSISTENT 1         // Set to 0 to turn both persistent modes (3 and 4) off completely.
#define PERSIST_MAX_N 32768         // The persistent mode is only tried up to this N (above it the overhead is negligible).
#define PERSIST_CHUNK_US 200000.0f  // Target run time of one persistent kernel launch (microseconds).
#define SPIN_LIMIT (1 << 24)        // Spin iterations before a waiting block gives up (a few seconds).
#define PROFILE_PHASES 1            // 1 = mode 4 prints a breakdown of where the time in a step goes (slightly slower).

// Layout of the small control block each GPU owns (indices into an int array, 128 bytes apart).
#define CTL_ARRIVE 0                // Blocks of this GPU that finished a step (cumulative).
#define CTL_FLAG   32               // Last step the OTHER GPU has finished (written by the other GPU).
#define CTL_ABORT  64               // Set if a wait timed out.
#define CTL_INTS   128

#if FAST_UNIT_FORCE
static_assert(G == H, "FAST_UNIT_FORCE needs G == H (and all masses equal to 1).");
#endif

// Globals
int N, DrawFlag;
float4 *P;              // Pinned host copy of positions (x, y, z, mass) used for drawing and for the initial state.
float4 *PB[2][2];       // PB[gpu][buffer]: double buffered device positions (x, y, z, mass). Every GPU holds all N.
float4 *VG[2];          // VG[gpu]: velocities of the bodies that GPU owns (x, y, z, unused).
int *Ctl[2];            // Control blocks for the persistent kernel.
unsigned long long *Prof; // Mode 4 phase timings (PROFILE_PHASES).
int ProfSteps;          // Steps covered by Prof.
float GlobeRadius, Diameter, Radius;
float Damp, DtF;
GLuint SphereList;

int Mode;               // 1 = one GPU, 2 = two GPUs (plain), 3 = two GPUs (persistent), 4 = one GPU (persistent).
int NG;                 // Number of GPUs actually used (1 or 2).
int NGmax;              // Number of GPUs available and usable.
int PeerOK;             // Direct peer access works in both directions.
int PChunk;             // Steps per persistent kernel launch (mode 3).
int PChunk4;            // Steps per persistent kernel launch (mode 4).
int CoopOK;             // GPU 0 supports cooperative launch (guarantees all blocks are resident).
int GraphBuilt;
int Dev[2];             // CUDA device ids.
int Cur;                // Which of the two position buffers holds the current state.
cudaStream_t S[2];
cudaEvent_t E[2];       // Used to order the two GPUs in mode 2.
cudaEvent_t CopyDone;
cudaGraphExec_t GraphExec;

typedef void (*StepKernel)(const float4*, float4*, float4*, float, float, float, int, int);
typedef void (*PersistKernel)(float4*, float4*, float4*, float4*, float4*, float, float, float, int, int, int, int*, int*);
typedef void (*Persist1Kernel)(float4*, float4*, float4*, float, float, float, int, int, int*, unsigned long long*);

struct Config
{
	StepKernel kern;
	PersistKernel pkern;
	Persist1Kernel p1kern;
	dim3 grid, block;
	size_t smem;
	int ioff;           // Global index of the first body this GPU owns.
	int bx, items, split;
};

struct Cand
{
	StepKernel k;
	PersistKernel pk;
	Persist1Kernel p1k;
	int bx, items;
};

Config Cfg1;            // Mode 1 configuration.
Config CfgD[2];         // Per GPU configuration for mode 2.
Config CfgP[2];         // Per GPU configuration for mode 3.
Config CfgP1;           // Configuration for mode 4.
Cand Cands[8];
int NumCands;

// Function prototypes
void cudaErrorCheck(const char *, int);
void keyPressed(unsigned char, int, int);
long elaspedTime(struct timeval, struct timeval);
void drawBodies();
void drawPicture();
void timer();
void syncAll(int);
void restoreState();
void initCands();
bool makeConfig(const Cand&, int, int, int, Config&);
bool isResident(const void*, const Config&);
void printProfile();
void launchStep(const Config&, cudaStream_t, const float4*, float4*, float4*, float);
float timeConfig(int, const Config&, int);
bool tuneConfig(int, int, int, Config&, bool);
void stepOnce(int, float);
bool runPersistent(int, int, float, float);
bool runPersistent1(const Config&, int, int, float, float);
float tunePersist1(Config&);
void printTime(const char*, float);
float timeMode(int, int);
float timeGraph();
void buildGraph();
void setup();
void nBody();
int main(int, char**);

void cudaErrorCheck(const char *file, int line)
{
	cudaError_t  error;
	error = cudaGetLastError();

	if(error != cudaSuccess)
	{
		printf("\n CUDA ERROR: message = %s, File = %s, Line = %d\n", cudaGetErrorString(error), file, line);
		exit(0);
	}
}

void keyPressed(unsigned char key, int x, int y)
{
	if(key == 's')
	{
		printf("\n The simulation is running.\n");
		timer();
	}
	
	if(key == 'q')
	{
		exit(0);
	}
}

// Calculating elasped time.
long elaspedTime(struct timeval start, struct timeval end)
{
	// tv_sec = number of seconds past the Unix epoch 01/01/1970
	// tv_usec = number of microseconds past the current second.
	
	long startTime = start.tv_sec * 1000000 + start.tv_usec; // In microseconds.
	long endTime = end.tv_sec * 1000000 + end.tv_usec; // In microseconds

	// Returning the total time elasped in microseconds
	return endTime - startTime;
}

// Draws whatever is currently in the host array P.
void drawBodies()
{
	glClear(GL_COLOR_BUFFER_BIT);
	glClear(GL_DEPTH_BUFFER_BIT);
	
	glColor3d(1.0,1.0,0.5);
	for(int i = 0; i < N; i++)
	{
		glPushMatrix();
		glTranslatef(P[i].x, P[i].y, P[i].z);
		glCallList(SphereList);   // Same 20x20 sphere as before, but compiled once.
		glPopMatrix();
	}
	
	glutSwapBuffers();
}

void drawPicture()
{
	cudaSetDevice(Dev[0]);
	cudaMemcpyAsync(P, PB[0][Cur], N*sizeof(float4), cudaMemcpyDeviceToHost, S[0]);
	cudaStreamSynchronize(S[0]);
	cudaErrorCheck(__FILE__, __LINE__);
	
	drawBodies();
}

void timer()
{	
	timeval start, end;
	long computeTime;
	
	drawPicture();
	gettimeofday(&start, NULL);
    		nBody();
    		for(int g = 0; g < NG; g++)
    		{
    			cudaSetDevice(Dev[g]);
    			cudaDeviceSynchronize();
    		}
		cudaErrorCheck(__FILE__, __LINE__);
    	gettimeofday(&end, NULL);
    	drawPicture();
    	
	computeTime = elaspedTime(start, end);
	printf("\n The compute time was %ld microseconds.\n\n", computeTime);
	printProfile();
}

// Fast reciprocal square root straight to the hardware instruction.
__device__ __forceinline__ float fastRsqrt(float x)
{
	float r;
	asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
	return r;
}

// One time step for the bodies [ioff, ioff + gridDim.x*BX*ITEMS): forces + velocity update + position update.
// The forces always sum over all n bodies. If pq is not NULL the new positions are also written to pq (the other GPU).
//   BX    = bodies (threads in x) per block per item. Compile time so the inner loop fully unrolls.
//   ITEMS = bodies handled by each thread (register blocking).
//   blockDim.y = number of groups that split the j (source) bodies between them.
// n is a power of 2, and the host guarantees chunk = n/blockDim.y is a multiple of BX.
// v is indexed locally (0 = body ioff), position arrays are indexed globally.
// Position loads use __ldcg (bypass L1) because in the persistent kernel the other GPU writes this data while we run.
template<int BX, int ITEMS>
__device__ __forceinline__ void stepBody(const float4* pold, float4* pnew, float4* pq, float4* v,
                                         float damp, float dtv, float dt, int n, int ioff, float4* smem)
{
	const int x = threadIdx.x;
	const int y = threadIdx.y;
	const int split = blockDim.y;
	const int lbase = blockIdx.x*BX*ITEMS;
	const int gbase = ioff + lbase;
	const int chunk = n/split;
	const int jbeg = y*chunk;
	const int ntiles = chunk/BX;
	const int bufSize = split*BX;
	
	float4 pp[ITEMS];
	float ax[ITEMS], ay[ITEMS], az[ITEMS];
	
	#pragma unroll
	for(int it = 0; it < ITEMS; it++)
	{
		pp[it] = __ldcg(pold + gbase + it*BX + x);
		ax[it] = 0.0f;
		ay[it] = 0.0f;
		az[it] = 0.0f;
	}
	
	// Load the first tile of this group's slice into shared buffer 0.
	smem[y*BX + x] = __ldcg(pold + jbeg + x);
	__syncthreads();
	
	int cur = 0;
	for(int t = 0; t < ntiles; t++)
	{
		// Start fetching the next tile now so its latency hides behind the math below.
		const bool more = (t + 1 < ntiles);
		float4 nxt = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
		if(more) nxt = __ldcg(pold + jbeg + (t + 1)*BX + x);
		
		const float4* sp = smem + cur*bufSize + y*BX;
		
		#pragma unroll 8
		for(int k = 0; k < BX; k++)
		{
			const float4 q = sp[k];   // Broadcast: every thread in the warp reads the same address.
			
			#pragma unroll
			for(int it = 0; it < ITEMS; it++)
			{
				const float dx = q.x - pp[it].x;
				const float dy = q.y - pp[it].y;
				const float dz = q.z - pp[it].z;
				const float d2 = fmaf(dz, dz, fmaf(dy, dy, fmaf(dx, dx, SOFTENING)));
				const float r  = fastRsqrt(d2);          // 1/d
				const float r2 = r*r;                    // 1/d^2
#if FAST_UNIT_FORCE
				const float u  = r2*r;                   // 1/d^3
				const float tt = fmaf(-r2, u, u);        // 1/d^3 - 1/d^5   (times G*m_i later)
#else
				const float s  = r2*(r*q.w);             // m_j/d^3
				const float tt = s*fmaf(-H, r2, G);      // m_j*(G/d^3 - H/d^5)
#endif
				ax[it] = fmaf(tt, dx, ax[it]);
				ay[it] = fmaf(tt, dy, ay[it]);
				az[it] = fmaf(tt, dz, az[it]);
			}
		}
		
		// The other buffer was last read during the previous tile, and every thread passed a barrier since then.
		if(more) smem[(cur^1)*bufSize + y*BX + x] = nxt;
		__syncthreads();
		cur ^= 1;
	}
	
	// Combine the partial sums of the groups (only when the j range was split).
	if(split > 1)
	{
		// All reads of the tile buffers finished at the barrier at the end of the loop.
		if(y > 0)
		{
			#pragma unroll
			for(int it = 0; it < ITEMS; it++)
			{
				smem[(y*ITEMS + it)*BX + x] = make_float4(ax[it], ay[it], az[it], 0.0f);
			}
		}
		__syncthreads();
		
		if(y == 0)
		{
			for(int yy = 1; yy < split; yy++)
			{
				#pragma unroll
				for(int it = 0; it < ITEMS; it++)
				{
					const float4 r = smem[(yy*ITEMS + it)*BX + x];
					ax[it] += r.x;
					ay[it] += r.y;
					az[it] += r.z;
				}
			}
		}
	}
	
	// Move the bodies.
	if(y == 0)
	{
		#pragma unroll
		for(int it = 0; it < ITEMS; it++)
		{
			const int li = lbase + it*BX + x;
			const int gi = ioff + li;
			const float m = pp[it].w;
			float4 vi = v[li];
			
#if FAST_UNIT_FORCE
			const float fs = G*m;
#else
			const float fs = m;
#endif
			const float fx = ax[it]*fs;
			const float fy = ay[it]*fs;
			const float fz = az[it]*fs;
			
			vi.x += ((fx - damp*vi.x)/m)*dtv;
			vi.y += ((fy - damp*vi.y)/m)*dtv;
			vi.z += ((fz - damp*vi.z)/m)*dtv;
			v[li] = vi;
			
			const float4 np = make_float4(pp[it].x + vi.x*dt, pp[it].y + vi.y*dt, pp[it].z + vi.z*dt, m);
			pnew[gi] = np;
			if(pq != NULL) pq[gi] = np;
		}
	}
}

// Modes 1 and 2: one launch per time step.
template<int BX, int ITEMS>
__global__ void __launch_bounds__(ITEMS == 1 ? 1024 : 256)
stepKernel(const float4* pold, float4* pnew, float4* v, float damp, float dtv, float dt, int n, int ioff)
{
	extern __shared__ float4 smem[];
	stepBody<BX, ITEMS>(pold, pnew, (float4*)0, v, damp, dtv, dt, n, ioff, smem);
}

// Mode 3: one launch runs nsteps time steps on this GPU while the other GPU does the same for its half.
// Step s reads bufA (s even) or bufB (s odd) and writes the other one, here and on the other GPU (peerA / peerB).
// All blocks of the grid must be resident at once (the host checks this), because blocks wait for each other.
// Mode 4 uses the same kernel on one GPU with peerA = peerB = pctl = NULL.
template<int BX, int ITEMS>
__global__ void __launch_bounds__(ITEMS == 1 ? 1024 : 256)
persistKernel(float4* bufA, float4* bufB, float4* peerA, float4* peerB, float4* v,
              float damp, float dt0, float dt, int n, int ioff, int nsteps, int* ctl, int* pctl)
{
	extern __shared__ float4 smem[];
	__shared__ int stopNow;
	
	const int nb = gridDim.x;
	const bool dual = (pctl != NULL);   // false = mode 4 (one GPU, no peer to send to or wait for).
	const bool lead = (threadIdx.x == 0 && threadIdx.y == 0);
	volatile int* arrive = ctl + CTL_ARRIVE;
	volatile int* flag   = ctl + CTL_FLAG;
	volatile int* abortf = ctl + CTL_ABORT;
	
	for(int s = 0; s < nsteps; s++)
	{
		const bool odd = ((s & 1) != 0);
		float4* po = odd ? bufB : bufA;
		float4* pn = odd ? bufA : bufB;
		float4* pq = odd ? peerA : peerB;
		
		stepBody<BX, ITEMS>(po, pn, pq, v, damp, (s == 0) ? dt0 : dt, dt, n, ioff, smem);
		
		// Make this block's position writes (including the ones sent to the other GPU) visible, then report in.
		if(threadIdx.y == 0)
		{
			if(dual) __threadfence_system();
			else     __threadfence();      // One GPU: a device-wide fence is enough and much cheaper.
		}
		__syncthreads();

		if(lead)
		{
			const int target = nb*(s + 1);
			const int old = atomicAdd(ctl + CTL_ARRIVE, 1);
			if(dual && old == target - 1)
			{
				// Last block of this GPU for this step: tell the other GPU our half of step s is done.
				__threadfence_system();
				*((volatile int*)(pctl + CTL_FLAG)) = s + 1;
			}
			
			// Wait until all blocks of this GPU finished step s (so the old buffer is free to be overwritten)
			// and the other GPU finished step s (so its half of the new positions has arrived).
			int spins = 0;
			while(*arrive < target || (dual && *flag < s + 1))
			{
				if(++spins > SPIN_LIMIT)
				{
					*abortf = 1;
					break;
				}
			}
			__threadfence();
			stopNow = *abortf;
		}
		__syncthreads();
		if(stopNow) return;
	}
}

// Mode 4: one GPU, one launch runs nsteps time steps. Built to keep the time between steps as short as possible:
//  - Each block owns its bodies for the whole launch, so their positions and velocities stay in registers across steps.
//    They are never reloaded from memory (only the other bodies' positions are read each step).
//  - Every thread in a column (same x) sums ALL of the j-split partial forces in the same order, so all of them hold
//    bit-identical copies of the new position and velocity. Only y == 0 writes them out.
//  - One memory fence per block per step (by thread 0, after __syncthreads, like cooperative groups' grid.sync()),
//    instead of one per y == 0 thread.
// With PROFILE_PHASES 1, thread 0 of block 0 adds up the clock cycles spent in each part of the step.
template<int BX, int ITEMS>
__global__ void __launch_bounds__(ITEMS == 1 ? 1024 : 256)
persist1Kernel(float4* bufA, float4* bufB, float4* v, float damp, float dt0, float dt, int n, int nsteps,
               int* ctl, unsigned long long* prof)
{
	extern __shared__ float4 smem[];
	__shared__ int stopNow;

	const int x = threadIdx.x;
	const int y = threadIdx.y;
	const int split = blockDim.y;
	const int base = blockIdx.x*BX*ITEMS;
	const int chunk = n/split;
	const int jbeg = y*chunk;
	const int ntiles = chunk/BX;
	const int bufSize = split*BX;
	const int nb = gridDim.x;
	const bool lead = (x == 0 && y == 0);
	volatile int* arrive = ctl + CTL_ARRIVE;
	volatile int* abortf = ctl + CTL_ABORT;
#if PROFILE_PHASES
	const bool prof0 = (lead && blockIdx.x == 0);
	unsigned long long ph[6] = {0, 0, 0, 0, 0, 0};
#endif

	// The bodies this column owns: loaded once, then kept in registers for the whole launch.
	float4 pp[ITEMS], vv[ITEMS];
	#pragma unroll
	for(int it = 0; it < ITEMS; it++)
	{
		pp[it] = __ldcg(bufA + base + it*BX + x);
		vv[it] = v[base + it*BX + x];
	}

	for(int s = 0; s < nsteps; s++)
	{
#if PROFILE_PHASES
		long long c0 = clock64();
#endif
		const bool odd = ((s & 1) != 0);
		const float4* po = odd ? bufB : bufA;
		float4* pn = odd ? bufA : bufB;
		const float dtv = (s == 0) ? dt0 : dt;

		float ax[ITEMS], ay[ITEMS], az[ITEMS];
		#pragma unroll
		for(int it = 0; it < ITEMS; it++)
		{
			ax[it] = 0.0f;
			ay[it] = 0.0f;
			az[it] = 0.0f;
		}

		// First tile of this group's slice.
		smem[y*BX + x] = __ldcg(po + jbeg + x);
		__syncthreads();
#if PROFILE_PHASES
		long long c1 = clock64();
#endif

		int cur = 0;
		for(int t = 0; t < ntiles; t++)
		{
			const bool more = (t + 1 < ntiles);
			float4 nxt = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
			if(more) nxt = __ldcg(po + jbeg + (t + 1)*BX + x);

			const float4* sp = smem + cur*bufSize + y*BX;

			#pragma unroll 8
			for(int k = 0; k < BX; k++)
			{
				const float4 q = sp[k];

				#pragma unroll
				for(int it = 0; it < ITEMS; it++)
				{
					const float dx = q.x - pp[it].x;
					const float dy = q.y - pp[it].y;
					const float dz = q.z - pp[it].z;
					const float d2 = fmaf(dz, dz, fmaf(dy, dy, fmaf(dx, dx, SOFTENING)));
					const float r  = fastRsqrt(d2);
					const float r2 = r*r;
#if FAST_UNIT_FORCE
					const float u  = r2*r;
					const float tt = fmaf(-r2, u, u);
#else
					const float sj = r2*(r*q.w);
					const float tt = sj*fmaf(-H, r2, G);
#endif
					ax[it] = fmaf(tt, dx, ax[it]);
					ay[it] = fmaf(tt, dy, ay[it]);
					az[it] = fmaf(tt, dz, az[it]);
				}
			}

			if(more) smem[(cur^1)*bufSize + y*BX + x] = nxt;
			__syncthreads();
			cur ^= 1;
		}
#if PROFILE_PHASES
		long long c2 = clock64();
#endif

		// Every thread sums every group's partial force for its column, in the same order (so the copies agree).
		if(split > 1)
		{
			#pragma unroll
			for(int it = 0; it < ITEMS; it++)
			{
				smem[(y*ITEMS + it)*BX + x] = make_float4(ax[it], ay[it], az[it], 0.0f);
			}
			__syncthreads();

			#pragma unroll
			for(int it = 0; it < ITEMS; it++)
			{
				float sx = 0.0f, sy = 0.0f, sz = 0.0f;
				#pragma unroll 8
				for(int yy = 0; yy < split; yy++)
				{
					const float4 r = smem[(yy*ITEMS + it)*BX + x];
					sx += r.x;
					sy += r.y;
					sz += r.z;
				}
				ax[it] = sx;
				ay[it] = sy;
				az[it] = sz;
			}
		}

		// Move the bodies (every thread, on its own copy). Only y == 0 publishes the new positions.
		#pragma unroll
		for(int it = 0; it < ITEMS; it++)
		{
			const float m = pp[it].w;
#if FAST_UNIT_FORCE
			const float fs = G*m;
#else
			const float fs = m;
#endif
			vv[it].x += ((ax[it]*fs - damp*vv[it].x)/m)*dtv;
			vv[it].y += ((ay[it]*fs - damp*vv[it].y)/m)*dtv;
			vv[it].z += ((az[it]*fs - damp*vv[it].z)/m)*dtv;
			pp[it].x += vv[it].x*dt;
			pp[it].y += vv[it].y*dt;
			pp[it].z += vv[it].z*dt;
			if(y == 0) pn[base + it*BX + x] = pp[it];
		}
#if PROFILE_PHASES
		long long c3 = clock64();
#endif

		// Grid barrier. The __syncthreads also keeps the next step's tile writes away from the partial sums above.
		__syncthreads();
#if PROFILE_PHASES
		long long c4 = clock64();
		long long c5 = c4;
#endif
		if(lead)
		{
			__threadfence();
			const int target = nb*(s + 1);
			atomicAdd(ctl + CTL_ARRIVE, 1);
#if PROFILE_PHASES
			c5 = clock64();
#endif
			int spins = 0;
			while(*arrive < target)
			{
				if(++spins > SPIN_LIMIT)
				{
					*abortf = 1;
					break;
				}
			}
			__threadfence();
			stopNow = *abortf;
		}
		__syncthreads();
#if PROFILE_PHASES
		if(prof0)
		{
			long long c6 = clock64();
			ph[0] += c1 - c0;   // Load first tile + __syncthreads.
			ph[1] += c2 - c1;   // Force loop.
			ph[2] += c3 - c2;   // Partial-force sum + move + store.
			ph[3] += c4 - c3;   // __syncthreads before the barrier.
			ph[4] += c5 - c4;   // Fence + arrive.
			ph[5] += c6 - c5;   // Waiting for the other blocks.
		}
#endif
		if(stopNow) break;
	}

	// Velocities go back to memory once, at the end of the launch.
	if(y == 0)
	{
		#pragma unroll
		for(int it = 0; it < ITEMS; it++)
		{
			v[base + it*BX + x] = vv[it];
		}
	}

#if PROFILE_PHASES
	if(prof0)
	{
		for(int q = 0; q < 6; q++) atomicAdd(prof + q, ph[q]);
	}
#else
	(void)prof;
#endif
}

// PROFILE_PHASES: prints the average clock cycles (and roughly microseconds) per step spent in each part of a
// mode 4 step, measured on block 0. Runs after the timing, so it does not change the time.
void printProfile()
{
#if PROFILE_PHASES
	if(Mode != 4 || ProfSteps == 0) return;
	unsigned long long h[6];
	cudaSetDevice(Dev[0]);
	cudaMemcpy(h, Prof, sizeof(h), cudaMemcpyDeviceToHost);
	int khz = 0;
	cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, Dev[0]);
	const char *names[6] = {"load first tile", "force loop", "sum + move + store", "syncthreads", "fence + arrive", "wait for other blocks"};
	printf(" Mode 4 step breakdown (block 0, average per step, us at %.0f MHz):\n", khz/1000.0);
	double total = 0.0;
	for(int q = 0; q < 6; q++)
	{
		double cyc = (double)h[q]/ProfSteps;
		total += cyc;
		printf("   %-22s %8.0f cycles  %6.2f us\n", names[q], cyc, cyc/(khz/1000.0));
	}
	printf("   %-22s %8.0f cycles  %6.2f us\n\n", "total", total, total/(khz/1000.0));
#endif
}

// Waits for the streams of the first ng GPUs.
void syncAll(int ng)
{
	for(int g = 0; g < ng; g++)
	{
		cudaSetDevice(Dev[g]);
		cudaStreamSynchronize(S[g]);
	}
}

// Puts the initial conditions (and zero velocity) back on every GPU.
void restoreState()
{
	size_t bytes = N*sizeof(float4);
	for(int g = 0; g < NGmax; g++)
	{
		cudaSetDevice(Dev[g]);
		cudaMemcpy(PB[g][0], P, bytes, cudaMemcpyHostToDevice);
		cudaMemcpy(PB[g][1], P, bytes, cudaMemcpyHostToDevice);
		cudaMemset(VG[g], 0, bytes);
		cudaMemset(Ctl[g], 0, CTL_INTS*sizeof(int));
		cudaDeviceSynchronize();
	}
	cudaErrorCheck(__FILE__, __LINE__);
	Cur = 0;
}

void addCand(StepKernel k, PersistKernel pk, Persist1Kernel p1k, int bx, int items)
{
	Cands[NumCands].k = k;
	Cands[NumCands].pk = pk;
	Cands[NumCands].p1k = p1k;
	Cands[NumCands].bx = bx;
	Cands[NumCands].items = items;
	NumCands++;
}

void initCands()
{
	NumCands = 0;
	addCand(stepKernel<32,1>,  persistKernel<32,1>, persist1Kernel<32,1>,  32,  1);
	addCand(stepKernel<64,1>,  persistKernel<64,1>, persist1Kernel<64,1>,  64,  1);
	addCand(stepKernel<128,1>, persistKernel<128,1>, persist1Kernel<128,1>, 128, 1);
	addCand(stepKernel<64,2>,  persistKernel<64,2>, persist1Kernel<64,2>,  64,  2);
	addCand(stepKernel<128,2>, persistKernel<128,2>, persist1Kernel<128,2>, 128, 2);
	addCand(stepKernel<128,4>, persistKernel<128,4>, persist1Kernel<128,4>, 128, 4);
}

// Builds a launch configuration if the combination is legal. nloc = number of bodies this GPU updates.
bool makeConfig(const Cand &cd, int split, int nloc, int ioff, Config &c)
{
	if(cd.items > 1 && split != 1) return false;      // Register blocked variants are limited to 256 threads.
	if(nloc % (cd.bx*cd.items) != 0) return false;
	if(cd.bx*split > 1024) return false;
	if(N/split < cd.bx) return false;                 // Each group needs at least one full tile.
	
	c.kern = cd.k;
	c.pkern = cd.pk;
	c.p1kern = cd.p1k;
	c.bx = cd.bx;
	c.items = cd.items;
	c.split = split;
	c.grid = dim3(nloc/(cd.bx*cd.items), 1, 1);
	c.block = dim3(cd.bx, split, 1);
	int slots = (2*split > split*cd.items) ? 2*split : split*cd.items;
	c.smem = (size_t)cd.bx*slots*sizeof(float4);
	c.ioff = ioff;
	return true;
}

// Can every block of the persistent kernel be resident at the same time?
bool isResident(const void *kern, const Config &c)
{
	cudaSetDevice(Dev[0]);
	int perSM = 0, numSMs = 0;
	cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, Dev[0]);
	cudaError_t e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSM, kern, c.block.x*c.block.y, c.smem);
	if(e != cudaSuccess)
	{
		cudaGetLastError();
		return false;
	}
	return perSM*numSMs >= (int)c.grid.x;
}

void launchStep(const Config &c, cudaStream_t s, const float4 *pin, float4 *pout, float4 *v, float dtv)
{
	c.kern<<<c.grid, c.block, c.smem, s>>>(pin, pout, v, Damp, dtv, DtF, N, c.ioff);
}

// Average time of one kernel launch (ms) on GPU g, or a huge number if the configuration does not launch.
float timeConfig(int g, const Config &c, int reps)
{
	cudaSetDevice(Dev[g]);
	
	// Untimed first launch loads / JIT compiles the kernel.
	launchStep(c, S[g], PB[g][0], PB[g][1], VG[g], DtF);
	cudaStreamSynchronize(S[g]);
	if(cudaGetLastError() != cudaSuccess) return 1.0e30f;
	
	cudaEvent_t t0, t1;
	cudaEventCreate(&t0);
	cudaEventCreate(&t1);
	cudaEventRecord(t0, S[g]);
	for(int r = 0; r < reps; r++)
	{
		launchStep(c, S[g], PB[g][0], PB[g][1], VG[g], DtF);
	}
	cudaEventRecord(t1, S[g]);
	cudaEventSynchronize(t1);
	
	float ms = 0.0f;
	cudaEventElapsedTime(&ms, t0, t1);
	cudaEventDestroy(t0);
	cudaEventDestroy(t1);
	if(cudaGetLastError() != cudaSuccess) return 1.0e30f;
	return ms/reps;
}

// Tries every legal configuration on GPU g and keeps the fastest. With needResident only configurations whose
// persistent kernel fits on the GPU all at once are considered. Returns false if nothing qualified.
bool tuneConfig(int g, int nloc, int ioff, Config &best, bool needResident)
{
	double work = (double)nloc*(double)N;
	int reps = (int)(1.0e10/work);
	if(reps < 3) reps = 3;
	if(reps > 200) reps = 200;
	
	float bestTime = 1.0e30f;
	best.kern = NULL;
	
	for(int ci = 0; ci < NumCands; ci++)
	{
		for(int split = 1; split <= 16; split <<= 1)
		{
			Config c;
			if(!makeConfig(Cands[ci], split, nloc, ioff, c)) continue;
			if(needResident && !isResident((const void*)Cands[ci].pk, c)) continue;
			float tm = timeConfig(g, c, reps);
			if(tm < bestTime)
			{
				bestTime = tm;
				best = c;
			}
		}
	}
	
	return best.kern != NULL;
}

// One time step for the state in buffer cur -> buffer cur^1, using the NG GPUs currently selected (modes 1 and 2).
void stepOnce(int cur, float dtv)
{
	const int nxt = cur^1;
	
	if(NG == 1)
	{
		cudaSetDevice(Dev[0]);
		launchStep(Cfg1, S[0], PB[0][cur], PB[0][nxt], VG[0], dtv);
	}
	else
	{
		const int half = N/2;
		
		// Each GPU updates its half, then sends it to the other GPU.
		for(int g = 0; g < 2; g++)
		{
			cudaSetDevice(Dev[g]);
			launchStep(CfgD[g], S[g], PB[g][cur], PB[g][nxt], VG[g], dtv);
			cudaMemcpyPeerAsync(PB[1-g][nxt] + g*half, Dev[1-g], PB[g][nxt] + g*half, Dev[g], half*sizeof(float4), S[g]);
			cudaEventRecord(E[g], S[g]);
		}
		// Neither GPU starts its next step until the other's half has arrived.
		for(int g = 0; g < 2; g++)
		{
			cudaSetDevice(Dev[g]);
			cudaStreamWaitEvent(S[g], E[1-g], 0);
		}
	}
}

// Mode 3: runs nsteps steps starting from buffer cur on both GPUs with the persistent kernel, and waits for them.
// The first step uses velocity step dt0, the others dtn. Returns false if anything went wrong.
bool runPersistent(int cur, int nsteps, float dt0, float dtn)
{
	// Zero the control blocks on both GPUs and make sure that is finished before either kernel starts,
	// otherwise one GPU could signal the other before the other's flag gets cleared.
	for(int g = 0; g < 2; g++)
	{
		cudaSetDevice(Dev[g]);
		cudaMemsetAsync(Ctl[g], 0, CTL_INTS*sizeof(int), S[g]);
	}
	syncAll(2);
	
	for(int g = 0; g < 2; g++)
	{
		cudaSetDevice(Dev[g]);
		const Config &c = CfgP[g];
		c.pkern<<<c.grid, c.block, c.smem, S[g]>>>(PB[g][cur], PB[g][cur^1], PB[1-g][cur], PB[1-g][cur^1], VG[g],
		                                          Damp, dt0, dtn, N, c.ioff, nsteps, Ctl[g], Ctl[1-g]);
	}
	syncAll(2);
	
	bool ok = true;
	for(int g = 0; g < 2; g++)
	{
		cudaSetDevice(Dev[g]);
		int a = 0;
		cudaMemcpy(&a, Ctl[g] + CTL_ABORT, sizeof(int), cudaMemcpyDeviceToHost);
		if(a != 0) ok = false;
	}
	if(cudaGetLastError() != cudaSuccess) ok = false;
	return ok;
}

// Mode 4: runs nsteps steps on GPU 0 alone with the persistent kernel (configuration c), starting from buffer cur,
// and waits for it. The first step uses velocity step dt0, the others dtn. Returns false if anything went wrong.
bool runPersistent1(const Config &c, int cur, int nsteps, float dt0, float dtn)
{
	cudaSetDevice(Dev[0]);
	cudaMemsetAsync(Ctl[0], 0, CTL_INTS*sizeof(int), S[0]);   // Stream order puts this before the kernel.

	float4 *a = PB[0][cur];
	float4 *b = PB[0][cur^1];
	float4 *v = VG[0];
	float damp = Damp;
	float d0 = dt0;
	float dn = dtn;
	int n = N;
	int ns = nsteps;
	int *ctl = Ctl[0];
	unsigned long long *prof = Prof;

	if(CoopOK)
	{
		// A cooperative launch fails cleanly (instead of hanging) if every block can't be resident at once.
		void *args[] = {&a, &b, &v, &damp, &d0, &dn, &n, &ns, &ctl, &prof};
		if(cudaLaunchCooperativeKernel((const void*)c.p1kern, c.grid, c.block, args, c.smem, S[0]) != cudaSuccess)
		{
			cudaGetLastError();
			return false;
		}
	}
	else
	{
		c.p1kern<<<c.grid, c.block, c.smem, S[0]>>>(a, b, v, damp, d0, dn, n, ns, ctl, prof);
	}

	if(cudaStreamSynchronize(S[0]) != cudaSuccess || cudaGetLastError() != cudaSuccess) return false;

	int ab = 0;
	cudaMemcpy(&ab, Ctl[0] + CTL_ABORT, sizeof(int), cudaMemcpyDeviceToHost);
	return ab == 0;
}

// Mode 4: times the persistent kernel itself for every configuration whose blocks all fit on GPU 0 at once,
// and keeps the fastest. Returns microseconds per step, or 1.0e30 if nothing worked.
float tunePersist1(Config &best)
{
	int reps = (int)(5.0e9/((double)N*(double)N));
	if(reps < 20) reps = 20;
	if(reps > 1000) reps = 1000;

	float bestTime = 1.0e30f;
	best.kern = NULL;

	for(int ci = 0; ci < NumCands; ci++)
	{
		for(int split = 1; split <= 32; split <<= 1)
		{
			Config c;
			if(!makeConfig(Cands[ci], split, N, 0, c)) continue;
			if(!isResident((const void*)Cands[ci].p1k, c)) continue;
			if(!runPersistent1(c, 0, 2, DtF, DtF)) continue;   // Warm up and make sure it works.

			struct timeval a, b;
			gettimeofday(&a, NULL);
			bool ok = runPersistent1(c, 0, reps, DtF, DtF);
			gettimeofday(&b, NULL);
			if(!ok) continue;

			float tm = (float)elaspedTime(a, b)/reps;
			if(tm < bestTime)
			{
				bestTime = tm;
				best = c;
			}
		}
	}
	return bestTime;
}

void printTime(const char *label, float t)
{
	if(t < 1.0e29f) printf("%s%.1f", label, t);
	else            printf("%sn/a", label);
}

// Wall clock microseconds per step in the given mode (kernels are warmed up first). 1.0e30 if the mode failed.
float timeMode(int mode, int reps)
{
	NG = (mode == 1) ? 1 : 2;
	
	struct timeval a, b;
	
	if(mode == 3)
	{
		if(!runPersistent(0, 2, DtF, DtF)) return 1.0e30f;   // Warm up (loads the kernel on both GPUs).
		gettimeofday(&a, NULL);
		bool ok = runPersistent(0, reps, DtF, DtF);
		gettimeofday(&b, NULL);
		if(!ok) return 1.0e30f;
		return (float)elaspedTime(a, b)/reps;
	}
	
	int cur = 0;
	stepOnce(cur, DtF);   // Warm up (loads the kernels on every GPU that is used).
	cur ^= 1;
	syncAll(NG);
	cudaErrorCheck(__FILE__, __LINE__);
	
	gettimeofday(&a, NULL);
	for(int r = 0; r < reps; r++)
	{
		stepOnce(cur, DtF);
		cur ^= 1;
	}
	syncAll(NG);
	gettimeofday(&b, NULL);
	cudaErrorCheck(__FILE__, __LINE__);
	
	return (float)elaspedTime(a, b)/reps;
}

// Mode 1 only: capture GRAPH_STEPS steps (PB[1] -> PB[0] -> PB[1] ...) into one graph.
void buildGraph()
{
	if(GraphBuilt) return;
	NG = 1;
	cudaSetDevice(Dev[0]);
	
	cudaGraph_t graph;
	cudaStreamBeginCapture(S[0], cudaStreamCaptureModeGlobal);
	for(int s = 0; s < GRAPH_STEPS/2; s++)
	{
		launchStep(Cfg1, S[0], PB[0][1], PB[0][0], VG[0], DtF);
		launchStep(Cfg1, S[0], PB[0][0], PB[0][1], VG[0], DtF);
	}
	cudaStreamEndCapture(S[0], &graph);
	cudaErrorCheck(__FILE__, __LINE__);
#if CUDART_VERSION >= 12000
	cudaGraphInstantiate(&GraphExec, graph, 0);
#else
	cudaGraphInstantiate(&GraphExec, graph, NULL, NULL, 0);
#endif
	cudaGraphDestroy(graph);
	cudaErrorCheck(__FILE__, __LINE__);
	GraphBuilt = 1;
	
	// Run it once to warm it up (skipped for big N, where that would take a long time and the launch cost does not matter).
	if(N <= 16384)
	{
		cudaGraphLaunch(GraphExec, S[0]);
		cudaStreamSynchronize(S[0]);
		cudaErrorCheck(__FILE__, __LINE__);
	}
}

// Microseconds per step of a (warm) graph launch.
float timeGraph()
{
	struct timeval a, b;
	cudaSetDevice(Dev[0]);
	cudaStreamSynchronize(S[0]);
	gettimeofday(&a, NULL);
	cudaGraphLaunch(GraphExec, S[0]);
	cudaStreamSynchronize(S[0]);
	gettimeofday(&b, NULL);
	cudaErrorCheck(__FILE__, __LINE__);
	return (float)elaspedTime(a, b)/GRAPH_STEPS;
}

void setup()
{
    	float randomAngle1, randomAngle2, randomRadius;
    	float d, dx, dy, dz;
    	int test;
    	size_t bytes = N*sizeof(float4);
	
    	Damp = 0.5;
	DtF = DT;
	
	// Find the GPUs. Two are used only if they are identical (so an even split is the right split).
	int count = 0;
	cudaGetDeviceCount(&count);
	cudaErrorCheck(__FILE__, __LINE__);
	Dev[0] = 0;
	Dev[1] = 1;
	NGmax = 1;
	if(count >= 2)
	{
		cudaDeviceProp p0, p1;
		cudaGetDeviceProperties(&p0, Dev[0]);
		cudaGetDeviceProperties(&p1, Dev[1]);
		if(p0.major == p1.major && p0.minor == p1.minor && p0.multiProcessorCount == p1.multiProcessorCount && strcmp(p0.name, p1.name) == 0)
		{
			NGmax = 2;
		}
	}
	
	cudaSetDevice(Dev[0]);
	cudaMallocHost(&P, bytes);   // Pinned host memory: faster copies.
	cudaErrorCheck(__FILE__, __LINE__);
	
	for(int g = 0; g < NGmax; g++)
	{
		cudaSetDevice(Dev[g]);
		cudaMalloc(&PB[g][0], bytes);
		cudaMalloc(&PB[g][1], bytes);
		cudaMalloc(&VG[g], bytes);
		cudaMalloc(&Ctl[g], CTL_INTS*sizeof(int));
		cudaStreamCreate(&S[g]);
		cudaEventCreateWithFlags(&E[g], cudaEventDisableTiming);
		cudaErrorCheck(__FILE__, __LINE__);
	}
	cudaSetDevice(Dev[0]);
	cudaEventCreateWithFlags(&CopyDone, cudaEventDisableTiming);
	cudaMalloc(&Prof, 6*sizeof(unsigned long long));
	cudaMemset(Prof, 0, 6*sizeof(unsigned long long));
	ProfSteps = 0;
	
	// Let the two GPUs read/write each other's memory directly if the hardware allows it.
	PeerOK = 0;
	if(NGmax == 2)
	{
		int can01 = 0, can10 = 0;
		cudaDeviceCanAccessPeer(&can01, Dev[0], Dev[1]);
		cudaDeviceCanAccessPeer(&can10, Dev[1], Dev[0]);
		if(can01)
		{
			cudaSetDevice(Dev[0]);
			cudaDeviceEnablePeerAccess(Dev[1], 0);
		}
		if(can10)
		{
			cudaSetDevice(Dev[1]);
			cudaDeviceEnablePeerAccess(Dev[0], 0);
		}
		cudaGetLastError();   // Ignore "already enabled" style errors.
		PeerOK = (can01 && can10);
	}
	cudaSetDevice(Dev[0]);
    	
	Diameter = pow(H/G, 1.0/(LJQ - LJP)); // This is the value where the force is zero for the L-J type force.
	Radius = Diameter/2.0;
	
	// Using the radius of a body and a 68% packing ratio to find the radius of a global sphere that should hold all the bodies.
	// Then we double this radius just so we can get all the bodies setup with no problems. 
	float totalVolume = float(N)*(4.0/3.0)*PI*Radius*Radius*Radius;
	totalVolume /= 0.68;
	float totalRadius = pow(3.0*totalVolume/(4.0*PI), 1.0/3.0);
	GlobeRadius = 2.0*totalRadius;
	
	// Randomly setting these bodies in the glaobal sphere (same random sequence as the original code).
	// The mass of every body is 1.0 and is stored in the w component.
	for(int i = 0; i < N; i++)
	{
		test = 0;
		while(test == 0)
		{
			// Get random position.
			randomAngle1 = ((float)rand()/(float)RAND_MAX)*2.0*PI;
			randomAngle2 = ((float)rand()/(float)RAND_MAX)*PI;
			randomRadius = ((float)rand()/(float)RAND_MAX)*GlobeRadius;
			P[i].x = randomRadius*cos(randomAngle1)*sin(randomAngle2);
			P[i].y = randomRadius*sin(randomAngle1)*sin(randomAngle2);
			P[i].z = randomRadius*cos(randomAngle2);
			
			// Making sure the balls centers are at least a diameter apart.
			// If they are not throw these positions away and try again.
			test = 1;
			for(int j = 0; j < i; j++)
			{
				dx = P[i].x-P[j].x;
				dy = P[i].y-P[j].y;
				dz = P[i].z-P[j].z;
				d = sqrt(dx*dx + dy*dy + dz*dz);
				if(d < Diameter)
				{
					test = 0;
					break;
				}
			}
		}
		P[i].w = 1.0f;
	}
	
	restoreState();
	
	// ---- Autotuning (all of this happens before the timed run) ----
	initCands();
	
	int coop = 0;
	cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, Dev[0]);
	CoopOK = coop;
	cudaGetLastError();
	
	NG = 1;
	GraphBuilt = 0;
	Mode = 1;
	PChunk = 1;
	PChunk4 = 1;
	if(!tuneConfig(0, N, 0, Cfg1, false))
	{
		printf("\n No usable kernel configuration was found.\n");
		exit(0);
	}
	
	int reps = (int)(2.0e10/((double)N*(double)N));
	if(reps < 3) reps = 3;
	if(reps > 100) reps = 100;
	
	// Mode 1: one GPU. For small N the real run uses graphs, so time that.
	restoreState();
	float t1;
	if(N <= 8192)
	{
		buildGraph();
		restoreState();
		t1 = timeGraph();
	}
	else
	{
		t1 = timeMode(1, reps);
	}
	restoreState();
	
	// Mode 4: one GPU, persistent kernel.
	float t4 = 1.0e30f;
	if(ENABLE_PERSISTENT && N <= PERSIST_MAX_N)
	{
		t4 = tunePersist1(CfgP1);
		restoreState();
	}
	
	// Modes 2 and 3: two GPUs.
	float t2 = 1.0e30f;
	float t3 = 1.0e30f;
	if(NGmax == 2)
	{
		if(tuneConfig(0, N/2, 0, CfgD[0], false))
		{
			CfgD[1] = CfgD[0];
			CfgD[1].ioff = N/2;
			t2 = timeMode(2, reps);
			restoreState();
		}
		
		if(ENABLE_PERSISTENT && PeerOK && N <= PERSIST_MAX_N && tuneConfig(0, N/2, 0, CfgP[0], true))
		{
			CfgP[1] = CfgP[0];
			CfgP[1].ioff = N/2;
			t3 = timeMode(3, reps);
			restoreState();
		}
	}
	
	// Pick the fastest. A two GPU mode must beat the best one GPU mode by the margin.
	Mode = 1;
	float bestSingle = t1;
	if(t4 < t1)
	{
		Mode = 4;
		bestSingle = t4;
	}
	float best = bestSingle;
	if(t2 < DUAL_GPU_MARGIN*bestSingle && t2 < best)
	{
		Mode = 2;
		best = t2;
	}
	if(t3 < DUAL_GPU_MARGIN*bestSingle && t3 < best)
	{
		Mode = 3;
		best = t3;
	}
	
	printTime("\n Autotune (us/step): 1 GPU = ", t1);
	printTime(", 1 GPU persistent = ", t4);
	if(NGmax == 2)
	{
		printTime(", 2 GPUs = ", t2);
		printTime(", 2 GPUs persistent = ", t3);
	}
	printf(" -> using mode %d.", Mode);
	
	if(Mode == 3)
	{
		PChunk = (int)(PERSIST_CHUNK_US/t3);
		if(PChunk < 2) PChunk = 2;
		if(PChunk > 1000000) PChunk = 1000000;
	}
	if(Mode == 4)
	{
		PChunk4 = (int)(PERSIST_CHUNK_US/t4);
		if(PChunk4 < 2) PChunk4 = 2;
		if(PChunk4 > 1000000) PChunk4 = 1000000;
	}
	
	NG = (Mode == 2 || Mode == 3) ? 2 : 1;
	
	if(Mode == 1)
	{
		printf("\n Kernel: block %dx%d, %d bodies/thread, grid %d.\n", Cfg1.bx, Cfg1.split, Cfg1.items, Cfg1.grid.x);
		buildGraph();
	}
	else if(Mode == 2)
	{
		printf("\n Kernel (each GPU): block %dx%d, %d bodies/thread, grid %d.\n", CfgD[0].bx, CfgD[0].split, CfgD[0].items, CfgD[0].grid.x);
	}
	else if(Mode == 3)
	{
		printf("\n Kernel (each GPU): block %dx%d, %d bodies/thread, grid %d, %d steps per launch.\n", CfgP[0].bx, CfgP[0].split, CfgP[0].items, CfgP[0].grid.x, PChunk);
	}
	else
	{
		printf("\n Kernel (persistent, %s launch): block %dx%d, %d bodies/thread, grid %d, %d steps per launch.\n", CoopOK ? "cooperative" : "plain", CfgP1.bx, CfgP1.split, CfgP1.items, CfgP1.grid.x, PChunk4);
	}
	restoreState();
	cudaSetDevice(Dev[0]);
	
	printf("\n To start timing go to the nBody window and type s.\n");
	printf("\n To quit type q in the nBody window.\n");
}

void nBody()
{
	float  t = 0.0;
	float dt = DtF;
	size_t bytes = N*sizeof(float4);
	
	// Same float accumulation as the original loop so we take exactly the same number of steps.
	int steps = 0;
	while(t < RUN_TIME)
	{
		t += dt;
		steps++;
	}
	
	// Make sure the current state is in buffer 0 on every GPU (only matters if the simulation is run more than once).
	if(Cur != 0)
	{
		for(int g = 0; g < NG; g++)
		{
			cudaSetDevice(Dev[g]);
			cudaMemcpyAsync(PB[g][0], PB[g][Cur], bytes, cudaMemcpyDeviceToDevice, S[g]);
		}
		syncAll(NG);
		Cur = 0;
	}
	
	// Modes 3 and 4: the persistent kernel does the whole run (in chunks), the first step being the half step in the velocity.
	if(!DrawFlag && (Mode == 3 || Mode == 4))
	{
		int left = steps;
		int first = 1;
		int pcur = 0;
		const int chunkSteps = (Mode == 3) ? PChunk : PChunk4;
#if PROFILE_PHASES
		if(Mode == 4)
		{
			cudaMemsetAsync(Prof, 0, 6*sizeof(unsigned long long), S[0]);
			ProfSteps = steps;
		}
#endif
		while(left > 0)
		{
			int c = (left < chunkSteps) ? left : chunkSteps;
			bool ok;
			if(Mode == 3) ok = runPersistent(pcur, c, first ? dt*0.5f : dt, dt);
			else          ok = runPersistent1(CfgP1, pcur, c, first ? dt*0.5f : dt, dt);
			if(!ok)
			{
				printf("\n The persistent kernel failed (timed out or CUDA error).\n");
				exit(0);
			}
			pcur ^= (c & 1);
			left -= c;
			first = 0;
		}
		Cur = pcur;
		return;
	}
	
	// First step is the half step in the velocity (t == 0 in the original code). Buffer 0 -> buffer 1.
	// (If drawing is on, mode 3 falls back to the plain 2 GPU path and mode 4 to the plain 1 GPU path below.)
	stepOnce(0, dt*0.5f);
	int cur = 1;
	int done = 1;
	
	if(DrawFlag)
	{
		// Draw after every DRAW_RATE+1 steps, like the original code, but let the GPUs run the next
		// chunk of steps while the CPU is busy drawing the previous one.
		const int chunk = DRAW_RATE + 1;
		int pending = 0;
		
		while(done < steps)
		{
			int next = (done/chunk + 1)*chunk;
			if(next > steps) next = steps;
			
			while(done < next)
			{
				stepOnce(cur, dt);
				cur ^= 1;
				done++;
			}
			cudaErrorCheck(__FILE__, __LINE__);
			
			if(pending)
			{
				cudaEventSynchronize(CopyDone);
				drawBodies();
				pending = 0;
			}
			
			if(done % chunk == 0)
			{
				cudaSetDevice(Dev[0]);
				cudaMemcpyAsync(P, PB[0][cur], bytes, cudaMemcpyDeviceToHost, S[0]);
				cudaEventRecord(CopyDone, S[0]);
				pending = 1;
			}
		}
		
		if(pending)
		{
			cudaEventSynchronize(CopyDone);
			drawBodies();
		}
	}
	else if(NG == 1)
	{
		// No drawing, one GPU: replay the captured graph (GRAPH_STEPS steps each, starting and ending with the state in buffer 1).
		cudaSetDevice(Dev[0]);
		int launches = (steps - done)/GRAPH_STEPS;
		for(int i = 0; i < launches; i++)
		{
			cudaGraphLaunch(GraphExec, S[0]);
		}
		done += launches*GRAPH_STEPS;
		
		// Left over steps.
		while(done < steps)
		{
			stepOnce(cur, dt);
			cur ^= 1;
			done++;
		}
		cudaErrorCheck(__FILE__, __LINE__);
	}
	else
	{
		// No drawing, two GPUs (mode 2).
		while(done < steps)
		{
			stepOnce(cur, dt);
			cur ^= 1;
			done++;
		}
		cudaErrorCheck(__FILE__, __LINE__);
	}
	
	syncAll(NG);
	cudaErrorCheck(__FILE__, __LINE__);
	Cur = cur;
}

int main(int argc, char** argv)
{
	if( argc < 3)
	{
		printf("\n You need to enter the number of bodies (an int)"); 
		printf("\n and if you want to draw the bodies as they move (1 draw, 0 don't draw),");
		printf("\n on the comand line.\n"); 
		exit(0);
	}
	else
	{
		N = atoi(argv[1]);
		DrawFlag = atoi(argv[2]);
	}
	
	// N must be a power of 2 and 256 < N < 262,144.
	if(N <= 256 || N >= 262144 || (N & (N - 1)) != 0)
	{
		printf("\n N must be a power of 2 with 256 < N < 262,144. You entered %d.\n", N);
		exit(0);
	}
	
	setup();
	
	int XWindowSize = 1000;
	int YWindowSize = 1000;
	
	glutInit(&argc,argv);
	glutInitDisplayMode(GLUT_DOUBLE | GLUT_DEPTH | GLUT_RGB);
	glutInitWindowSize(XWindowSize,YWindowSize);
	glutInitWindowPosition(0,0);
	glutCreateWindow("nBody Challenge");
	GLfloat light_position[] = {1.0, 1.0, 1.0, 0.0};
	GLfloat light_ambient[]  = {0.0, 0.0, 0.0, 1.0};
	GLfloat light_diffuse[]  = {1.0, 1.0, 1.0, 1.0};
	GLfloat light_specular[] = {1.0, 1.0, 1.0, 1.0};
	GLfloat lmodel_ambient[] = {0.2, 0.2, 0.2, 1.0};
	GLfloat mat_specular[]   = {1.0, 1.0, 1.0, 1.0};
	GLfloat mat_shininess[]  = {10.0};
	glClearColor(0.0, 0.0, 0.0, 0.0);
	glShadeModel(GL_SMOOTH);
	glColorMaterial(GL_FRONT, GL_AMBIENT_AND_DIFFUSE);
	glLightfv(GL_LIGHT0, GL_POSITION, light_position);
	glLightfv(GL_LIGHT0, GL_AMBIENT, light_ambient);
	glLightfv(GL_LIGHT0, GL_DIFFUSE, light_diffuse);
	glLightfv(GL_LIGHT0, GL_SPECULAR, light_specular);
	glLightModelfv(GL_LIGHT_MODEL_AMBIENT, lmodel_ambient);
	glMaterialfv(GL_FRONT, GL_SPECULAR, mat_specular);
	glMaterialfv(GL_FRONT, GL_SHININESS, mat_shininess);
	glEnable(GL_LIGHTING);
	glEnable(GL_LIGHT0);
	glEnable(GL_COLOR_MATERIAL);
	glEnable(GL_DEPTH_TEST);
	glutKeyboardFunc(keyPressed);
	glutDisplayFunc(drawPicture);
	
	// Build the sphere once. Drawing a body is now just a translate + call list.
	SphereList = glGenLists(1);
	glNewList(SphereList, GL_COMPILE);
		glutSolidSphere(Radius,20,20);
	glEndList();
	
	float3 eye = {0.0f, 0.0f, 2.0f*GlobeRadius};
	float near = 0.2;
	float far = 5.0*GlobeRadius;
	
	glMatrixMode(GL_PROJECTION);
	glLoadIdentity();
	glFrustum(-0.2, 0.2, -0.2, 0.2, near, far);
	glMatrixMode(GL_MODELVIEW);
	glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
	gluLookAt(eye.x, eye.y, eye.z, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0);
	
	glutMainLoop();
	return 0;
}

