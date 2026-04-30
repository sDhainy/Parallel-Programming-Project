#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>


#define MAX_SAMPLES   200000    
#define MAX_FEATURES  64        
#define LINE_BUF_SIZE 4096
#define HAS_HEADER    1        

int K_CANDIDATES[]= {5, 7};
int M_CANDIDATES[]= {6, 8};
int N_K_CANDIDATES= 2;
int N_M_CANDIDATES= 2;

#define N_FOLDS 3             
#define MAX_TRAIN_FOR_CV 4000  

#define IDX(i, j, n_features) ((i) * (n_features) + (j))


typedef struct {
    int idx;
    float score;
} FeatureScore;


static void die(const char *msg) {
    fprintf(stderr, "Error: %s\n", msg);
    exit(EXIT_FAILURE);
}

int count_columns(const char *line) {
    int count=1;
    for (const char *p=line; *p; ++p) {
        if (*p == ',') count++;
    }
    return count;
}

void shuffle_ints(int *arr, int n) {
    for (int i=n-1;i>0;--i) {
        int j=rand() % (i + 1);
        int tmp= arr[i];
        arr[i]= arr[j];
        arr[j]= tmp;
    }
}

int read_csv(const char *filename,
             float *X,
             int   *y,
             int   *n_features_out)
{
    FILE *f = fopen(filename, "r");
    if (!f) die("Cannot open CSV file");

    char line[LINE_BUF_SIZE];
    int n_samples = 0;
    int n_features = -1;
    if (!fgets(line, sizeof(line), f)) {
        die("Empty CSV file");
    }

    if (HAS_HEADER) {
        if (!fgets(line, sizeof(line), f)) {
            die("CSV has header but no data");
        }
    }

    n_features = count_columns(line) - 1; 
    if (n_features <= 0 || n_features > MAX_FEATURES) {
        die("Invalid number of features in CSV");
    }
    *n_features_out = n_features;

    do {
        char *token;
        int col = 0;

        token = strtok(line, ",\n\r");
        while (token != NULL) {
            if (col < n_features) {
                X[IDX(n_samples, col, n_features)] = (float)atof(token);
            } else {
                y[n_samples] = atoi(token);
            }
            col++;
            token = strtok(NULL, ",\n\r");
        }

        n_samples++;
        if (n_samples >= MAX_SAMPLES) {
            fprintf(stderr, "Warning: reached MAX_SAMPLES, stopping read.\n");
            break;
        }
    } while (fgets(line, sizeof(line), f));

    fclose(f);
    return n_samples;
}

void normalize_features(float *X, int n_samples, int n_features) {
    float *mean = (float *)calloc(n_features, sizeof(float));
    float *var  = (float *)calloc(n_features, sizeof(float));
    if (!mean || !var) die("Allocation failed in normalize_features");

    for (int j = 0; j < n_features; ++j) {
        double sum = 0.0;
        for (int i = 0; i < n_samples; ++i) {
            sum += X[IDX(i, j, n_features)];
        }
        mean[j] = (float)(sum / n_samples);
    }
    for (int j = 0; j < n_features; ++j) {
        double sum_sq = 0.0;
        for (int i = 0; i < n_samples; ++i) {
            float diff = X[IDX(i, j, n_features)] - mean[j];
            sum_sq += diff * diff;
        }
        var[j] = (float)(sum_sq / n_samples);
    }
    for (int j = 0; j < n_features; ++j) {
        float std = sqrtf(var[j] + 1e-8f); 
        for (int i = 0; i < n_samples; ++i) {
            X[IDX(i, j, n_features)] =
                (X[IDX(i, j, n_features)] - mean[j]) / std;
        }
    }

    free(mean);
    free(var);
}
void compute_feature_scores(const float *X,
                            const int   *y,
                            const int   *train_idx,
                            int n_train,
                            int n_features,
                            FeatureScore *scores)
{
    double sum_y = 0.0, sum_y2 = 0.0;
    for (int t = 0; t < n_train; ++t) {
        int i = train_idx[t];
        double val = (double)y[i];
        sum_y  += val;
        sum_y2 += val * val;
    }
    double mean_y = sum_y / n_train;
    double var_y  = (sum_y2 / n_train) - (mean_y * mean_y);
    double std_y  = sqrt(var_y + 1e-8);

    for (int j = 0; j < n_features; ++j) {
        double sum_x = 0.0, sum_x2 = 0.0, sum_xy = 0.0;

        for (int t = 0; t < n_train; ++t) {
            int i = train_idx[t];
            double x = X[IDX(i, j, n_features)];
            double yy = (double)y[i];

            sum_x  += x;
            sum_x2 += x * x;
            sum_xy += x * yy;
        }

        double mean_x = sum_x / n_train;
        double var_x  = (sum_x2 / n_train) - (mean_x * mean_x);
        double std_x  = sqrt(var_x + 1e-8);

        double cov_xy = (sum_xy / n_train) - (mean_x * mean_y);
        double corr   = cov_xy / (std_x * std_y + 1e-8);

        scores[j].idx   = j;
        scores[j].score = (float)fabs(corr);  
    }
}

int compare_feature_score_desc(const void *a, const void *b) {
    const FeatureScore *fa = (const FeatureScore *)a;
    const FeatureScore *fb = (const FeatureScore *)b;
    if (fb->score > fa->score) return 1;
    else if (fb->score < fa->score) return -1;
    else return 0;
}

int knn_predict_one(const float *X,
                    const int   *y,
                    const int   *train_idx,
                    int n_train,
                    int n_features,
                    const int   *feat_order,  
                    int n_selected_features,
                    int query_idx,
                    int K_value)
{
    float *dist = (float *)malloc(n_train * sizeof(float));
    int   *lbl  = (int   *)malloc(n_train * sizeof(int));
    if (!dist || !lbl) die("Allocation failed in knn_predict_one");

    for (int t = 0; t < n_train; ++t) {
        int i = train_idx[t];  
        float d = 0.0f;

        for (int fj = 0; fj < n_selected_features; ++fj) {
            int j = feat_order[fj];
            float diff =
                X[IDX(query_idx, j, n_features)] -
                X[IDX(i,         j, n_features)];
            d += diff * diff;
        }
        dist[t] = d;          
        lbl[t]  = y[i];
    }

    int count0 = 0, count1 = 0;
    int K_eff = (K_value < n_train) ? K_value : n_train;

    for (int k = 0; k < K_eff; ++k) {
        int min_idx = k;
        float min_dist = dist[k];
        for (int t = k + 1; t < n_train; ++t) {
            if (dist[t] < min_dist) {
                min_dist = dist[t];
                min_idx = t;
            }
        }
        if (min_idx != k) {
            float tmpd = dist[k];
            int   tmpl = lbl[k];
            dist[k]    = dist[min_idx];
            lbl[k]     = lbl[min_idx];
            dist[min_idx] = tmpd;
            lbl[min_idx]  = tmpl;
        }

        if (lbl[k] == 1) count1++;
        else             count0++;
    }

    free(dist);
    free(lbl);

    return (count1 >= count0) ? 1 : 0;
}
float evaluate_accuracy(const float *X,
                        const int   *y,
                        const int   *train_idx,    
                        int n_train,
                        const int   *eval_idx,    
                        int n_eval,
                        int n_features,
                        const int   *feat_order,
                        int n_selected_features,
                        int K_value)
{
    int correct = 0;
    for (int e = 0; e < n_eval; ++e) {
        int q_idx = eval_idx[e];
        int pred = knn_predict_one(
            X, y,
            train_idx, n_train,
            n_features,
            feat_order,
            n_selected_features,
            q_idx,
            K_value
        );
        if (pred == y[q_idx]) correct++;
    }
    return 100.0f * (float)correct / (float)n_eval;
}
float kfold_cv(const float *X,
               const int   *y,
               const int   *train_idx,
               int n_train,
               int n_features,
               const int   *feat_order,
               int n_selected_features,
               int K_value)
{
    int fold_sizes[N_FOLDS];
    int start_idx[N_FOLDS];

    int base = n_train / N_FOLDS;
    int extra = n_train % N_FOLDS;
    int pos = 0;

    for (int f = 0; f < N_FOLDS; ++f) {
        fold_sizes[f] = base + (f < extra ? 1 : 0);
        start_idx[f]  = pos;
        pos += fold_sizes[f];
    }

    float acc_sum = 0.0f;

    for (int f = 0; f < N_FOLDS; ++f) {
        int val_start = start_idx[f];
        int val_size  = fold_sizes[f];
        int fold_train_count = n_train - val_size;
        int *fold_train_idx = (int *)malloc(fold_train_count * sizeof(int));
        int *fold_val_idx   = (int *)malloc(val_size      * sizeof(int));
        if (!fold_train_idx || !fold_val_idx) {
            die("Allocation failed in kfold_cv");
        }
        for (int i = 0; i < val_size; ++i) {
            fold_val_idx[i] = train_idx[val_start + i];
        }
        int ct = 0;
        for (int i = 0; i < n_train; ++i) {
            if (i >= val_start && i < val_start + val_size) continue;
            fold_train_idx[ct++] = train_idx[i];
        }

        float acc = evaluate_accuracy(
            X, y,
            fold_train_idx, fold_train_count,
            fold_val_idx,   val_size,
            n_features,
            feat_order,
            n_selected_features,
            K_value
        );

        acc_sum += acc;

        free(fold_train_idx);
        free(fold_val_idx);
    }

    return acc_sum / (float)N_FOLDS;
}
int main(void) {
    const char *filename="water_quality_dataset.csv"; 

    static float X[MAX_SAMPLES * MAX_FEATURES];
    static int   y[MAX_SAMPLES];

    int n_features;
    int n_samples = read_csv(filename, X, y, &n_features);

    printf("Loaded %d samples, %d features.\n", n_samples, n_features);
    normalize_features(X, n_samples, n_features);
    printf("Features normalized (mean ~0, std ~1).\n");
    int *indices = (int *)malloc(n_samples * sizeof(int));
    if (!indices) die("Allocation failed for indices");
    for (int i = 0; i < n_samples; ++i) indices[i] = i;

    srand((unsigned)time(NULL));
    shuffle_ints(indices, n_samples);

    int n_train = (int)(0.8 * n_samples);
    int n_test  = n_samples - n_train;

    int *train_idx = (int *)malloc(n_train * sizeof(int));
    int *test_idx  = (int *)malloc(n_test  * sizeof(int));
    if (!train_idx || !test_idx) die("Allocation failed for train/test indices");

    for (int i = 0; i < n_train; ++i) train_idx[i] = indices[i];
    for (int i = 0; i < n_test;  ++i) test_idx[i]  = indices[n_train + i];

    free(indices);

    printf("Train samples: %d, Test samples: %d\n", n_train, n_test);
    int n_train_cv = n_train;
    int *train_idx_cv = train_idx;  

    if (n_train > MAX_TRAIN_FOR_CV) {
        n_train_cv = MAX_TRAIN_FOR_CV;
        train_idx_cv = (int *)malloc(n_train_cv * sizeof(int));
        if (!train_idx_cv) die("Allocation failed for train_idx_cv");
        for (int i = 0; i < n_train_cv; ++i) {
            train_idx_cv[i] = train_idx[i];
        }
        printf("Using only %d samples (out of %d) for CV to keep it fast.\n",
               n_train_cv, n_train);
    } else {
        printf("Using all %d training samples for CV.\n", n_train_cv);
    }

    FeatureScore *scores = (FeatureScore *)malloc(n_features * sizeof(FeatureScore));
    if (!scores) die("Allocation failed for feature scores");
    compute_feature_scores(X, y, train_idx_cv, n_train_cv, n_features, scores);
    qsort(scores, n_features, sizeof(FeatureScore), compare_feature_score_desc);
    int *feat_order = (int *)malloc(n_features * sizeof(int));

    if (!feat_order) die("Allocation failed for feat_order");
    for (int j = 0; j < n_features; ++j) {
        feat_order[j] = scores[j].idx;
    }

    printf("Top 5 features by correlation score:\n");
    for (int j = 0; j < n_features && j < 5; ++j) {
        printf("  rank %d: feature %d, score=%.4f\n",
               j+1, scores[j].idx, scores[j].score);
    }

    float best_cv_acc= -1.0f;
    int   best_k= 5;
    int   best_m= n_features;

    clock_t start_opt = clock();

    for (int mi= 0; mi < N_M_CANDIDATES; ++mi) {
        int m= M_CANDIDATES[mi];
        if (m> n_features) continue; 

        for (int ki = 0; ki < N_K_CANDIDATES; ++ki) {
            int k_value = K_CANDIDATES[ki];

            float cv_acc = kfold_cv(
                X, y,
                train_idx_cv, n_train_cv,
                n_features,
                feat_order, m,
                k_value
            );

            printf("CV: m=%d features, k=%d -> %.2f%%\n",
                   m, k_value, cv_acc);

            if (cv_acc > best_cv_acc) {
                best_cv_acc = cv_acc;
                best_k = k_value;
                best_m = m;
            }
        }
    }

    clock_t end_opt = clock();
    double elapsed_opt = (double)(end_opt - start_opt) / CLOCKS_PER_SEC;

    printf("\nBest CV config: m=%d features, k=%d with CV accuracy=%.2f%%\n",
           best_m, best_k, best_cv_acc);
    printf("Optimization (CV) time: %.3f seconds\n", elapsed_opt);

    clock_t start_test = clock();
    float test_acc = evaluate_accuracy(
        X, y,
        train_idx, n_train,  
        test_idx,  n_test,  
        n_features,
        feat_order,
        best_m,
        best_k
    );
    clock_t end_test = clock();
    double elapsed_test = (double)(end_test - start_test) / CLOCKS_PER_SEC;

    printf("\nTest accuracy with optimized k=%d, m=%d: %.2f%%\n",
           best_k, best_m, test_acc);
    printf("Test classification time (sequential): %.3f seconds\n",
           elapsed_test);

    if (train_idx_cv != train_idx) {
        free(train_idx_cv);
    }
    free(train_idx);
    free(test_idx);
    free(scores);
    free(feat_order);

    return 0;
}
