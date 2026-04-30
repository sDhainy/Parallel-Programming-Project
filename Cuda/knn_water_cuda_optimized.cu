#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <ctime>
#include <cuda_runtime.h>

#define MAX_SAMPLES   200000
#define MAX_FEATURES  64
#define LINE_BUF_SIZE 4096
#define HAS_HEADER    1
#define K_VALUE       7
#define K_MAX         16
#define IDX(i,j,nf) ((i)*(nf)+(j))
#define TILE_TRAIN 128

static void die(const char *m){fprintf(stderr,"Error: %s\n",m);exit(1);} 

int count_columns(const char *line){
    int c=1; for(const char*p=line;*p;++p) if(*p==',') c++; return c;
}

int read_csv(const char *filename, float *X,int *y,int *n_features_out){
    FILE *f=fopen(filename,"r");
    if(!f) die("open csv");
    char line[LINE_BUF_SIZE];
    int n_samples=0,n_features=-1;
    if(!fgets(line,sizeof(line),f)) die("empty csv");
    if(HAS_HEADER){
        if(!fgets(line,sizeof(line),f)) die("header no data");
    }
    n_features=count_columns(line)-1;
    if(n_features<=0||n_features>MAX_FEATURES) die("bad features");
    *n_features_out=n_features;
    do{
        char *token; int col=0;
        token=strtok(line,",\n\r");
        while(token){
            if(col<n_features) X[IDX(n_samples,col,n_features)]=(float)atof(token);
            else y[n_samples]=atoi(token);
            col++; token=strtok(NULL,",\n\r");
        }
        n_samples++;
        if(n_samples>=MAX_SAMPLES) break;
    }while(fgets(line,sizeof(line),f));
    fclose(f);
    return n_samples;
}

void normalize_features(float *X,int n_samples,int n_features){
    float *mean=(float*)calloc(n_features,sizeof(float));
    float *var =(float*)calloc(n_features,sizeof(float));
    if(!mean||!var) die("norm alloc");
    for(int j=0;j<n_features;++j){
        double s=0.0; 
        for(int i=0;i<n_samples;++i) s+=X[IDX(i,j,n_features)];
        mean[j]=(float)(s/n_samples);
    }
    for(int j=0;j<n_features;++j){
        double ss=0.0; 
        for(int i=0;i<n_samples;++i){
            float d=X[IDX(i,j,n_features)]-mean[j]; 
            ss+=d*d;
        }
        var[j]=(float)(ss/n_samples);
    }
    for(int j=0;j<n_features;++j){
        float std=sqrtf(var[j]+1e-8f);
        for(int i=0;i<n_samples;++i){
            X[IDX(i,j,n_features)]=(X[IDX(i,j,n_features)]-mean[j])/std;
        }
    }
    free(mean); 
    free(var);
}

__global__
void knn_kernel_tiled(const float * __restrict__ X, const int * __restrict__ y,
                const int * __restrict__ train_idx, int n_train,
                const int * __restrict__ test_idx,  int n_test,
                int n_features, int K,
                int *pred_out)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_test) return;

    int q_idx = test_idx[tid];
    float qfeat[MAX_FEATURES];
    for(int f=0; f<n_features; ++f) qfeat[f] = X[IDX(q_idx, f, n_features)];

    float best_dist[K_MAX];
    int   best_label[K_MAX];
    for (int i=0;i<K;++i){ best_dist[i]=1e30f; best_label[i]=0; }

    extern __shared__ float s_mem[];
    float *s_train = s_mem;
    int   *s_lbl   = (int*)(s_mem + TILE_TRAIN * n_features);

    for(int tbase=0; tbase < n_train; tbase += TILE_TRAIN){
        int tile_n = min(TILE_TRAIN, n_train - tbase);
        for(int i = threadIdx.x; i < tile_n; i += blockDim.x){
            int src = train_idx[tbase + i];
            int base = i * n_features;
            for(int f=0; f<n_features; ++f){
                s_train[base + f] = X[IDX(src, f, n_features)];
            }
            s_lbl[i] = y[src];
        }
        __syncthreads();

        for(int i=0; i<tile_n; ++i){
            float d = 0.0f;
            int base = i * n_features;
            for(int f=0; f<n_features; ++f){
                float diff = qfeat[f] - s_train[base + f];
                d += diff*diff;
            }
            int worst_idx = 0; 
            float worst_d = best_dist[0];
            for(int kk=1; kk<K; ++kk){ 
                if(best_dist[kk] > worst_d){ 
                    worst_d = best_dist[kk]; 
                    worst_idx = kk; 
                } 
            }
            if (d < worst_d){ 
                best_dist[worst_idx] = d; 
                best_label[worst_idx] = s_lbl[i]; 
            }
        }
        __syncthreads();
    }

    int c0=0,c1=0;
    for (int k=0;k<K;++k){ 
        if (best_label[k]==1) c1++; 
        else c0++; 
    }
    pred_out[tid] = (c1>=c0)?1:0;
}

static void checkCuda(cudaError_t e, const char *msg){
    if(e!=cudaSuccess){ 
        fprintf(stderr,"CUDA error %s: %s\n", msg, cudaGetErrorString(e)); 
        exit(1);
    }
}

int main(){
    static float X[MAX_SAMPLES*MAX_FEATURES];
    static int   y[MAX_SAMPLES];

    int n_features;
    int n_samples = read_csv("water_quality_dataset.csv", X, y, &n_features);

    normalize_features(X, n_samples, n_features);

    int *indices=(int*)malloc(n_samples*sizeof(int));
    for(int i=0;i<n_samples;++i) indices[i]=i;
    srand((unsigned)time(NULL));
    for(int i=n_samples-1;i>0;--i){ 
        int j=rand()%(i+1); 
        int t=indices[i]; 
        indices[i]=indices[j]; 
        indices[j]=t; 
    }

    int n_train=(int)(0.8*n_samples);
    int n_test =n_samples - n_train;
    int *train_idx=(int*)malloc(n_train*sizeof(int));
    int *test_idx =(int*)malloc(n_test *sizeof(int));
    for(int i=0;i<n_train;++i) train_idx[i]=indices[i];
    for(int i=0;i<n_test;++i)  test_idx[i] =indices[n_train+i];
    free(indices);

    float *d_X; int *d_y;
    int *d_train_idx, *d_test_idx, *d_pred;
    size_t size_X = (size_t)n_samples * n_features * sizeof(float);
    checkCuda(cudaMalloc(&d_X, size_X), "malloc d_X");
    checkCuda(cudaMalloc(&d_y, n_samples * sizeof(int)), "malloc d_y");
    checkCuda(cudaMalloc(&d_train_idx, n_train * sizeof(int)), "malloc d_train_idx");
    checkCuda(cudaMalloc(&d_test_idx,  n_test  * sizeof(int)), "malloc d_test_idx");
    checkCuda(cudaMalloc(&d_pred,      n_test  * sizeof(int)), "malloc d_pred");

    checkCuda(cudaMemcpy(d_X, X, size_X, cudaMemcpyHostToDevice), "memcpy X");
    checkCuda(cudaMemcpy(d_y, y, n_samples*sizeof(int), cudaMemcpyHostToDevice), "memcpy y");
    checkCuda(cudaMemcpy(d_train_idx, train_idx, n_train*sizeof(int), cudaMemcpyHostToDevice), "memcpy train_idx");
    checkCuda(cudaMemcpy(d_test_idx,  test_idx,  n_test *sizeof(int), cudaMemcpyHostToDevice), "memcpy test_idx");

    int blockSize = 256; 
    int minGridSize;
    size_t dynamicSMem = (size_t)TILE_TRAIN * n_features * sizeof(float) + TILE_TRAIN * sizeof(int);
    cudaOccupancyMaxPotentialBlockSize(&minGridSize, (int*)&blockSize, (void*)knn_kernel_tiled, dynamicSMem, 0);
    int grid = (n_test + blockSize - 1) / blockSize;

    cudaEvent_t start, stop;
    checkCuda(cudaEventCreate(&start), "create start");
    checkCuda(cudaEventCreate(&stop),  "create stop");

    checkCuda(cudaEventRecord(start), "record start");
    knn_kernel_tiled<<<grid, blockSize, dynamicSMem>>>(d_X, d_y, d_train_idx, n_train, d_test_idx, n_test, n_features, K_VALUE, d_pred);
    checkCuda(cudaGetLastError(), "kernel launch");
    checkCuda(cudaEventRecord(stop), "record stop");
    checkCuda(cudaEventSynchronize(stop), "sync stop");

    float elapsedMs = 0.0f; 
    checkCuda(cudaEventElapsedTime(&elapsedMs, start, stop), "elapsed");

    int *pred = (int*)malloc(n_test*sizeof(int));
    checkCuda(cudaMemcpy(pred, d_pred, n_test*sizeof(int), cudaMemcpyDeviceToHost), "memcpy pred");

    int correct=0; 
    for(int idx=0; idx<n_test; ++idx){ 
        int q_idx = test_idx[idx]; 
        if(pred[idx]==y[q_idx]) correct++; 
    }
    float acc = 100.0f * (float)correct / (float)n_test;
    printf("CUDA: accuracy=%.2f%%, kernel time=%.3f ms (%.3f s)\n", acc, elapsedMs, elapsedMs/1000.0f);

    free(train_idx); 
    free(test_idx); 
    free(pred);
    checkCuda(cudaFree(d_X), "free d_X");
    checkCuda(cudaFree(d_y), "free d_y");
    checkCuda(cudaFree(d_train_idx), "free train_idx");
    checkCuda(cudaFree(d_test_idx), "free test_idx");
    checkCuda(cudaFree(d_pred), "free d_pred");

    checkCuda(cudaEventDestroy(start), "destroy start");
    checkCuda(cudaEventDestroy(stop), "destroy stop");

    return 0;
}
