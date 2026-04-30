#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <mpi.h>

#define MAX_SAMPLES   200000
#define MAX_FEATURES  64
#define LINE_BUF_SIZE 4096
#define HAS_HEADER    1
#define K_VALUE       7

#define IDX(i,j,nf) ((i)*(nf)+(j))

static void die(const char *m){fprintf(stderr,"Error: %s\n",m);MPI_Abort(MPI_COMM_WORLD,1);exit(1);}

int count_columns(const char *line){
    int c=1; for(const char*p=line;*p;++p) if(*p==',') c++; return c;
}

int read_csv_root(const char *filename,
             float *X,int *y,int *n_features_out){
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
        if(n_samples>=MAX_SAMPLES){fprintf(stderr,"MAX_SAMPLES\n");break;}
    }while(fgets(line,sizeof(line),f));
    fclose(f);
    return n_samples;
}

void normalize_features(float *X,int n_samples,int n_features){
    float *mean=(float*)calloc(n_features,sizeof(float));
    float *var =(float*)calloc(n_features,sizeof(float));
    if(!mean||!var) die("norm alloc");
    for(int j=0;j<n_features;++j){
        double s=0.0; for(int i=0;i<n_samples;++i) s+=X[IDX(i,j,n_features)];
        mean[j]=(float)(s/n_samples);
    }
    for(int j=0;j<n_features;++j){
        double ss=0.0; for(int i=0;i<n_samples;++i){
            float d=X[IDX(i,j,n_features)]-mean[j]; ss+=d*d;
        }
        var[j]=(float)(ss/n_samples);
    }
    for(int j=0;j<n_features;++j){
        float std=sqrtf(var[j]+1e-8f);
        for(int i=0;i<n_samples;++i){
            X[IDX(i,j,n_features)]=(X[IDX(i,j,n_features)]-mean[j])/std;
        }
    }
    free(mean); free(var);
}

int knn_predict_one(const float *X,const int *y,
                    const int *train_idx,int n_train,
                    int n_features,int query_idx,int K){
    float *dist=(float*)malloc(n_train*sizeof(float));
    int   *lbl =(int*)  malloc(n_train*sizeof(int));
    if(!dist||!lbl) die("knn alloc");
    for(int t=0;t<n_train;++t){
        int i=train_idx[t]; float d=0.0f;
        for(int j=0;j<n_features;++j){
            float diff=X[IDX(query_idx,j,n_features)]-X[IDX(i,j,n_features)];
            d+=diff*diff;
        }
        dist[t]=d; lbl[t]=y[i];
    }
    int c0=0,c1=0;
    int K_eff=(K<n_train)?K:n_train;
    for(int k=0;k<K_eff;++k){
        int mi=k; float md=dist[k];
        for(int t= k+1; t<n_train; ++t){
            if(dist[t]<md){md=dist[t];mi=t;}
        }
        if(mi!=k){
            float td=dist[k]; dist[k]=dist[mi]; dist[mi]=td;
            int tl=lbl[k]; lbl[k]=lbl[mi]; lbl[mi]=tl;
        }
        if(lbl[k]==1) c1++; else c0++;
    }
    free(dist); free(lbl);
    return (c1>=c0)?1:0;
}

int main(int argc,char**argv){
    MPI_Init(&argc,&argv);
    int rank,size;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&size);

    static float X[MAX_SAMPLES*MAX_FEATURES];
    static int   y[MAX_SAMPLES];

    int n_features=0;
    int n_samples=0;

    if(rank==0){
        n_samples=read_csv_root("water_quality_dataset.csv",X,y,&n_features);
        normalize_features(X,n_samples,n_features);

        int *indices=(int*)malloc(n_samples*sizeof(int));
        for(int i=0;i<n_samples;++i) indices[i]=i;
        srand((unsigned)time(NULL));
        for(int i=n_samples-1;i>0;--i){
            int j=rand()%(i+1);
            int t=indices[i]; indices[i]=indices[j]; indices[j]=t;
        }
        int n_train=(int)(0.8*n_samples);
        int n_test =n_samples - n_train;
    
        int *train_idx=(int*)malloc(n_train*sizeof(int));
        int *test_idx =(int*)malloc(n_test *sizeof(int));
        for(int i=0;i<n_train;++i) train_idx[i]=indices[i];
        for(int i=0;i<n_test;++i)  test_idx[i] =indices[n_train+i];
        free(indices);

    
        int sizes[3]={n_samples,n_features,n_train};
        MPI_Bcast(sizes,3,MPI_INT,0,MPI_COMM_WORLD);
        int n_train_recv=sizes[2];
        MPI_Bcast(&n_test,1,MPI_INT,0,MPI_COMM_WORLD);

        MPI_Bcast(X,n_samples*n_features,MPI_FLOAT,0,MPI_COMM_WORLD);
        MPI_Bcast(y,n_samples,MPI_INT,0,MPI_COMM_WORLD);
        MPI_Bcast(train_idx,n_train_recv,MPI_INT,0,MPI_COMM_WORLD);
        MPI_Bcast(test_idx, n_test,MPI_INT,0,MPI_COMM_WORLD);

        int local_test_start, local_test_end;
        int base=n_test/size, extra=n_test%size;
        if(rank<extra){
            local_test_start=rank*(base+1);
            local_test_end  =local_test_start+base+1;
        }else{
            local_test_start=extra*(base+1)+(rank-extra)*base;
            local_test_end  =local_test_start+base;
        }

        clock_t t0=clock();
        int local_correct=0;
        for(int idx=local_test_start; idx<local_test_end; ++idx){
            int q_idx=test_idx[idx];
            int pred=knn_predict_one(X,y,train_idx,n_train_recv,
                                     n_features,q_idx,K_VALUE);
            if(pred==y[q_idx]) local_correct++;
        }

        int global_correct=0;
        MPI_Reduce(&local_correct,&global_correct,1,MPI_INT,MPI_SUM,0,MPI_COMM_WORLD);
        clock_t t1=clock();
        double elapsed=(double)(t1-t0)/CLOCKS_PER_SEC;

        float acc=100.0f*(float)global_correct/(float)n_test;
        printf("MPI ranks=%d: accuracy=%.2f%%, time=%.3f s\n",size,acc,elapsed);

        free(train_idx); free(test_idx);
    } else {
       
        int sizes[3];
        MPI_Bcast(sizes,3,MPI_INT,0,MPI_COMM_WORLD);
        n_samples=sizes[0]; n_features=sizes[1];
        int n_train=sizes[2];
        int n_test;
        MPI_Bcast(&n_test,1,MPI_INT,0,MPI_COMM_WORLD);

    
        MPI_Bcast(X,n_samples*n_features,MPI_FLOAT,0,MPI_COMM_WORLD);
        MPI_Bcast(y,n_samples,MPI_INT,0,MPI_COMM_WORLD);
        int *train_idx=(int*)malloc(n_train*sizeof(int));
        int *test_idx =(int*)malloc(n_test *sizeof(int));
        MPI_Bcast(train_idx,n_train,MPI_INT,0,MPI_COMM_WORLD);
        MPI_Bcast(test_idx, n_test,MPI_INT,0,MPI_COMM_WORLD);

        int local_test_start, local_test_end;
        int base=n_test/size, extra=n_test%size;
        if(rank<extra){
            local_test_start=rank*(base+1);
            local_test_end  =local_test_start+base+1;
        }else{
            local_test_start=extra*(base+1)+(rank-extra)*base;
            local_test_end  =local_test_start+base;
        }

        int local_correct=0;
        for(int idx=local_test_start; idx<local_test_end; ++idx){
            int q_idx=test_idx[idx];
            int pred=knn_predict_one(X,y,train_idx,n_train,
                                     n_features,q_idx,K_VALUE);
            if(pred==y[q_idx]) local_correct++;
        }
        MPI_Reduce(&local_correct,NULL,1,MPI_INT,MPI_SUM,0,MPI_COMM_WORLD);
        free(train_idx); free(test_idx);
    }

    MPI_Finalize();
    return 0;
}
