// Single caller per layer. Reads finish before returning slots to the MLX stream.
#include <dispatch/dispatch.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <sys/uio.h>
#include <time.h>

enum { N=256, FIELDS=9, MAX_ROUTES=64, WORKERS=8, STRIDE=1769472 };
typedef struct {
    int capacity, used, layer, fd, slot[N], lru[N], failed;
    char *data[FIELDS];
} Layer;
typedef struct {
    Layer *layer;
    int count, jobs, source[MAX_ROUTES], dst[MAX_ROUTES], err[MAX_ROUTES];
} Batch;

Layer *new_layer(int capacity, int index, int fd, void **buffers) {
    if (capacity < 1 || capacity>N || index<0 || index>=40 || fd<0 || !buffers) return NULL;
    Layer *l=calloc(1,sizeof(*l));
    if (!l) return NULL;
    l->capacity=capacity; l->layer=index; l->fd=fd;
    for (int i=0;i<N;i++) l->slot[i]=-1;
    for (int k=0;k<FIELDS;k++) {
        if (!buffers[k]) { free(l); return NULL; }
        l->data[k]=buffers[k];
    }
    return l;
}
void close_layer(Layer *l) { free(l); }

static void read_experts(void *arg, size_t worker) {
    Batch *b=arg;
    Layer *l=b->layer;
    for (int j=(int)worker;j<b->count;j+=b->jobs) {
        struct iovec iov[FIELDS];
        for (int k=0;k<FIELDS;k++) {
            size_t size=(k%3==0)?524288:32768;
            iov[k]=(struct iovec){l->data[k]+size*b->dst[j],size};
        }
        off_t off=((off_t)l->layer*N+b->source[j])*STRIDE;
        ssize_t got;
        do { got=preadv(l->fd,iov,FIELDS,off); } while (got<0 && errno==EINTR);
        if(got!=STRIDE) b->err[j]=got<0?errno:EIO;
    }
}

int route_batch(Layer *l,const uint32_t *ids,int n,uint32_t *out,uint64_t *stat) {
    if (!l || !ids || !out || !stat || n<1 || n>MAX_ROUTES) return EINVAL;
    if(l->failed) return EIO;
    int unique=0;
    uint8_t seen[N]={0};
    Batch b={.layer=l};
    for(int i=0;i<n;i++){
        unsigned k=ids[i];
        if(k>=N)return ERANGE;
        if(!seen[k]) {seen[k]=1; unique++;}
    }
    if(unique>l->capacity)return ENOSPC;
    // Move every existing hit to the end before choosing victims.
    for(int i=0;i<n;i++){
        int k=(int)ids[i];
        if(!seen[k])continue;
        seen[k]=0;
        if(l->slot[k]<0){b.source[b.count++]=k;continue;}
        int j=l->used-1;
        while(j>=0 && l->lru[j]!=k) j--;
        if(j<0){l->failed=1;return EIO;}
        memmove(l->lru+j,l->lru+j+1,(l->used-1-j)*sizeof(int));
        l->lru[l->used-1]=k;
    }
    for(int i=0;i<b.count;i++){
        int s=l->used;
        if(s==l->capacity){
            int old=l->lru[0];
            s=l->slot[old]; l->slot[old]=-1;
            --l->used;
            memmove(l->lru,l->lru+1,l->used*sizeof(int));
        }
        l->lru[l->used++]=b.source[i];
        b.dst[i]=l->slot[b.source[i]]=s;
    }
    stat[0]=unique; stat[1]=b.count; stat[2]=0;
    if(b.count){
        uint64_t start=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        b.jobs=b.count<WORKERS?b.count:WORKERS;
        if (b.jobs==1) read_experts(&b,0);
        else dispatch_apply_f(b.jobs,DISPATCH_APPLY_AUTO,&b,read_experts);
        stat[2]=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-start;
        for(int j=0;j<b.count;j++) if(b.err[j]){l->failed=1;return b.err[j];}
    }
    for(int i=0;i<n;i++)out[i]=(uint32_t)l->slot[ids[i]];
    return 0;
}
