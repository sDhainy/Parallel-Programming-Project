
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>

#define MAX_SAMPLES   200000
#define MAX_FEATURES  64
#define LINE_BUF_SIZE 4096
#define HAS_HEADER    1
#define K_VALUE       7    
#define IDX(i,j,nf) ((i)*(nf) + (j))

typedef struct {
    int idx;
    float score;
} FeatureScore;

static float *g_X = NULL;
static int   *g_y = NULL;
static int   *g_train_idx = NULL;
static int   *g_test_idx  = NULL;
static int    g_n_train = 0;
static int    g_n_test  = 0;
static int    g_n_features = 0;
static int    g_K = K_VALUE;

typedef struct {
    int thread_id;
    int start;
    int end;
    int correct;
} ThreadArgs;

static void die(const char *msg) {
    fprintf(stderr, "Error: %s\n", msg);
    exit(EXIT_FAILURE);
}

int count_columns(const char *line) {
    int c=1;
    for (const char *p=line;*p;++p) if (*p==',') c++;
    return c;
}

int read_csv(const char *filename,
             float *X,
             int   *y,
             int   *n_features_out)
{
    FILE *f= fopen(filename, "r");
    if (!f) die("Cannot open CSV file");

    char line[LINE_BUF_SIZE];
    int n_samples= 0;
    int n_features= -1;

    if (!fgets(line, sizeof(line), f)) die("Empty CSV");

    if (HAS_HEADER) {
        if (!fgets(line, sizeof(line), f)) die("Header but no data");
    }

    n_features = count_columns(line) - 1;
    if (n_features <= 0 || n_features > MAX_FEATURES) die("Invalid feature count");
    *n_features_out = n_features;

    do {
        char *token;
        int col = 0;
        token = strtok(line, ",\n\r");
        while (token) {
            if (col < n_features)
                X[IDX(n_samples, col, n_features)] = (float)atof(token);
            else
                y[n_samples] = atoi(token);
            col++;
            token = strtok(NULL, ",\n\r");
        }
        n_samples++;
        if (n_samples >= MAX_SAMPLES) {
            fprintf(stderr, "Reached MAX_SAMPLES\n");
            break;
        }
    } while (fgets(line, sizeof(line), f));

    fclose(f);
    return n_samples;
}

void normalize_features(float *X, int n_samples, int n_features) {
    float *mean= (float*)calloc(n_features, sizeof(float));
    float *var = (float*)calloc(n_features, sizeof(float));
    if (!mean || !var) die("norm alloc");

    for (int j=0;j<n_features;++j) {
        double s=0.0;
        for (int i=0;i<n_samples;++i) s += X[IDX(i,j,n_features)];
        mean[j]= (float)(s/n_samples);
    }
    for (int j=0;j<n_features;++j) {
        double ss=0.0;
        for (int i=0;i<n_samples;++i) {
            float d= X[IDX(i,j,n_features)] - mean[j];
            ss+= d*d;
        }
        var[j]= (float)(ss/n_samples);
    }
    for (int j=0;j<n_features;++j) {
        float std = sqrtf(var[j] + 1e-8f);
        for (int i=0;i<n_samples;++i) {
            X[IDX(i,j,n_features)] =
                (X[IDX(i,j,n_features)] - mean[j]) / std;
        }
    }
    free(mean); free(var);
}

int knn_predict_one(const float *X,
                    const int   *y,
                    const int   *train_idx,
                    int n_train,
                    int n_features,
                    int query_idx,
                    int K)
{
    float *dist= (float*)malloc(n_train*sizeof(float));
    int   *lbl = (int*)  malloc(n_train*sizeof(int));
    if (!dist||!lbl) die("knn alloc");
    for (int t=0;t<n_train;++t) {
        int i= train_idx[t];
        float d=0.0f;
        for (int j=0;j<n_features;++j) {
            float diff = X[IDX(query_idx,j,n_features)] -
                         X[IDX(i,       j,n_features)];
            d+=diff*diff;
        }
        dist[t]=d; lbl[t]=y[i];
    }
    int count0=0,count1=0;
    int K_eff = (K<n_train)?K:n_train;
    for (int k=0;k<K_eff;++k) {
        int min_idx = k;
        float md = dist[k];
        for (int t=k+1;t<n_train;++t) {
            if (dist[t]<md) {md=dist[t];min_idx=t;}
        }
        if (min_idx!=k) {
            float td=dist[k]; dist[k]=dist[min_idx]; dist[min_idx]=td;
            int tl=lbl[k]; lbl[k]=lbl[min_idx]; lbl[min_idx]=tl;
        }
        if (lbl[k]==1) count1++; else count0++;
    }
    free(dist); free(lbl);
    return (count1>=count0)?1:0;
}

void* thread_func(void *arg) {
    ThreadArgs *ta=(ThreadArgs*)arg;
    int start=ta->start;
    int end=ta->end;
    int local_correct=0;

    for (int idx=start; idx < end; ++idx) {
        int q_idx=g_test_idx[idx];
        int pred=knn_predict_one(g_X, g_y,
                                   g_train_idx, g_n_train,
                                   g_n_features,
                                   q_idx, g_K);
        if (pred==g_y[q_idx]) local_correct++;
    }
    ta->correct=local_correct;
    return NULL;
}

int main(int argc, char **argv) {
    int n_threads = 4;
    if (argc >= 2) n_threads = atoi(argv[1]);
    if (n_threads <= 0) n_threads = 4;

    static float X[MAX_SAMPLES * MAX_FEATURES];
    static int   y[MAX_SAMPLES];

    int n_features;
    int n_samples = read_csv("water_quality_dataset.csv", X, y, &n_features);
    printf("Loaded %d samples, %d features\n", n_samples, n_features);

    normalize_features(X, n_samples, n_features);
    printf("Normalized features\n");

    int *indices = (int*)malloc(n_samples*sizeof(int));
    for (int i=0;i<n_samples;++i) indices[i]=i;
    srand((unsigned)time(NULL));
    for (int i=n_samples-1;i>0;--i) {
        int j = rand() % (i+1);
        int t = indices[i]; indices[i]=indices[j]; indices[j]=t;
    }

    int n_train= (int)(0.8*n_samples);
    int n_test= n_samples - n_train;
    int *train_idx= (int*)malloc(n_train*sizeof(int));
    int *test_idx= (int*)malloc(n_test *sizeof(int));
    for (int i=0;i<n_train;++i) train_idx[i]=indices[i];
    for (int i=0;i<n_test;++i)  test_idx[i] =indices[n_train+i];
    free(indices);

    g_X=X; g_y=y;
    g_train_idx=train_idx;
    g_test_idx=test_idx;
    g_n_train=n_train;
    g_n_test=n_test;
    g_n_features=n_features;

    printf("Train=%d, Test=%d, K=%d, Threads=%d\n",
           n_train, n_test, g_K, n_threads);

    clock_t t0=clock();

    pthread_t *threads=(pthread_t*)malloc(n_threads*sizeof(pthread_t));
    ThreadArgs *args=(ThreadArgs*)malloc(n_threads*sizeof(ThreadArgs));

    int chunk=(n_test + n_threads - 1)/n_threads;
    for (int t=0;t<n_threads;++t) {
        args[t].thread_id=t;
        args[t].start=t*chunk;
        args[t].end=(t+1)*chunk;
        if (args[t].end > n_test) args[t].end=n_test;
        args[t].correct=0;
        pthread_create(&threads[t], NULL, thread_func, &args[t]);
    }

    int total_correct=0;
    for (int t=0;t<n_threads;++t) {
        pthread_join(threads[t], NULL);
        total_correct += args[t].correct;
    }

    clock_t t1=clock();
    double elapsed=(double)(t1 - t0) / CLOCKS_PER_SEC;
    float acc=100.0f*(float)total_correct / (float)n_test;

    printf("Pthreads: accuracy=%.2f%%, time=%.3f s\n", acc, elapsed);

    free(train_idx); free(test_idx);
    free(threads); free(args);
    return 0;
}
