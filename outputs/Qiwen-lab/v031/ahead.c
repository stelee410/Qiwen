// One caller. Each layer has two speculative physical slots invisible to LRU.
// New reads never target slots referenced by earlier MLX work in this forward.
#include <dispatch/dispatch.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <sys/uio.h>
#include <time.h>
enum {N=256, MAX_ROUTES=64, FIELDS=9, STRIDE=1769472, WIDTH=2};
typedef struct Layer Layer;
typedef struct {Layer *l; int src, dst, err;} Read;
struct Layer {
    int capacity, used, index, fd, slot[N], lru[N], failed, pending;
    char *data[FIELDS];
    Read prep[WIDTH];
    dispatch_group_t group;
};

Layer *create(int capacity,int index,int fd,void **buffers){
    if(capacity<1 || capacity>N || index<0 || index>=40 || fd<0 || !buffers) return NULL;
    Layer *l=calloc(1,sizeof(*l));
    if(!l)return NULL;
    l->capacity=capacity; l->index=index; l->fd=fd;
    for(int i=0;i<N;i++) l->slot[i]=-1;
    for(int k=0;k<FIELDS;k++){
        if(!buffers[k]){free(l);return NULL;}
        l->data[k]=buffers[k];
    }
    for(int i=0;i<WIDTH;i++)l->prep[i]=(Read){l,-1,capacity+i,0};
    l->group=dispatch_group_create();
    if(!l->group){free(l);return NULL;}
    return l;
}

void drain(Layer *l){ if(l)dispatch_group_wait(l->group,DISPATCH_TIME_FOREVER); }
void destroy(Layer *l){
    if(!l)return;
    drain(l);
    dispatch_release(l->group);
    free(l);
}

static void read_job(void *arg){
    Read *r=arg;
    Layer *l=r->l;
    struct iovec vec[FIELDS];
    for(int k=0;k<FIELDS;k++){
        size_t size=k%3==0?524288:32768;
        vec[k]=(struct iovec){l->data[k]+size*r->dst,size};
    }
    off_t off=((off_t)l->index*N+r->src)*STRIDE;
    ssize_t got;
    do {got=preadv(l->fd,vec,FIELDS,off);}while(got<0 && errno==EINTR);
    r->err=got==STRIDE?0:(got<0?errno:EIO);
}
typedef struct {Read buf[MAX_ROUTES]; int count,jobs;} Batch;
static void worker(void *ctx,size_t i){
    Batch *b=ctx;
    for(int j=(int)i;j<b->count;j+=b->jobs)read_job(&b->buf[j]);
}

int forecast(Layer *l,const uint32_t *ids,int k){
    if(!l || !ids || k<1 || k>8)return EINVAL;
    if(l->failed)return EIO;
    if(l->pending)return EBUSY;
    for(int i=0;i<k;i++)if(ids[i]>=N)return ERANGE;
    for(int i=0;i<k && l->pending<WIDTH;i++){
        int id=ids[i];
        if(l->slot[id]>=0 || (l->pending && l->prep[0].src==id))continue;
        Read *r=&l->prep[l->pending++];
        r->src=id;
        dispatch_group_async_f(l->group,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),r,read_job);
    }
    return 0;
}

// st: requests, misses, exposed I/O ns, prefetched, used, ready, join ns
int route(Layer *l,const uint32_t *ids,int n,uint32_t *out,uint64_t *st){
    if(!l || !ids || !out || !st || n<1 || n>MAX_ROUTES)return EINVAL;
    if(l->failed)return EIO;
    memset(st,0,7*sizeof(*st));
    uint8_t seen[N]={0};
    int missing[MAX_ROUTES],m=0;
    for(int i=0;i<n;i++){
        unsigned k=ids[i];
        if(k>=N)return ERANGE;
        if(!seen[k]){seen[k]=1;st[0]++;}
    }
    if(st[0]>(uint64_t)l->capacity)return ENOSPC;
    uint64_t start=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    int ready=0;
    if(l->pending){
        ready=dispatch_group_wait(l->group,DISPATCH_TIME_NOW)==0;
        if(!ready)drain(l);
        st[6]=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-start;
        for(int i=0;i<l->pending;i++){
            if(l->prep[i].err){l->failed=1;return l->prep[i].err;}
        }
    }
    for(int i=0;i<n;i++){
        int k=ids[i];
        if(!seen[k])continue;
        seen[k]=0;
        if(l->slot[k]<0){missing[m++]=k;continue;}
        int j=l->used-1;
        while(j>=0 && l->lru[j]!=k)j--;
        if(j<0){l->failed=1;return EIO;}
        memmove(l->lru+j,l->lru+j+1,(l->used-1-j)*sizeof(int));
        l->lru[l->used-1]=k;
    }
    Batch b={.count=0};
    for(int i=0;i<m;i++){
        int id=missing[i],s=l->used;
        if(s==l->capacity){
            int old=l->lru[0];
            s=l->slot[old];l->slot[old]=-1;
            --l->used;
            memmove(l->lru,l->lru+1,l->used*sizeof(int));
        }
        int hit=0;
        for(int j=0;j<l->pending;j++){
            Read *r=&l->prep[j];
            if(r->src!=id)continue;
            // Exchange physical slots only after confirming the real token route.
            int tmp=r->dst;r->dst=s;s=tmp;
            st[4]++;st[5]+=ready;
            hit=1;break;
        }
        if(!hit)b.buf[b.count++]=(Read){l,id,s,0};
        l->slot[id]=s;
        l->lru[l->used++]=id;
    }
    st[1]=m;st[3]=l->pending;l->pending=0;
    st[2]=st[6];
    if(b.count){
        start=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        b.jobs=b.count<8?b.count:8;
        if(b.jobs==1)read_job(b.buf);
        else dispatch_apply_f(b.jobs,DISPATCH_APPLY_AUTO,&b,worker);
        st[2]+=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-start;
        for(int i=0;i<b.count;i++)if(b.buf[i].err){l->failed=1;return b.buf[i].err;}
    }
    for(int i=0;i<n;i++)out[i]=l->slot[ids[i]];
    return 0;
}
