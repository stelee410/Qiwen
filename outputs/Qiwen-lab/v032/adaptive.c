// One caller. Each layer has two speculative physical slots invisible to LRU.
// New reads never target slots referenced by earlier MLX work in this forward.
#include <dispatch/dispatch.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <sys/uio.h>
#include <time.h>
#include <math.h>
enum {N=256, MAX_ROUTES=64, FIELDS=9, STRIDE=1769472, WIDTH=2};
typedef struct Layer Layer;
typedef struct {Layer *l; int src, dst, err;} Read;
// Online residual logistic classifier. The frozen prior uses the v0.31 cutoff.
// All examples in a step are scored BEFORE observing any actual expert id.
enum {TOP=12, D=5};
typedef struct {
    int id, rank, baseline, issued;
    float x[D], p0, p;
} Candidate;
typedef struct {
    Candidate items[TOP];
    int count, active, learning;
    float weights[D], expert[N];
    double steps, examples, actual_loss, prior_loss, prior_reads, prior_hits;
    double reads, hits, changed, updates;
} Learner;

struct Layer {
    Learner learner;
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

static float sigmoid(float x){ return 1.0f/(1.0f+expf(-x)); }
static float clip(float x){ return fmaxf(-3.0f,fminf(3.0f,x)); }

int advise(Layer *l,const float *logits,int n,int width,int learning){
    if(!l || !logits || n!=N || width<0 || width>8) return EINVAL;
    if(l->failed)return EIO;
    Learner *a=&l->learner;
    if(a->active || l->pending)return EBUSY;
    // Stable descending order. Never predict from the actual next-layer route.
    float values[TOP];int top[TOP];
    for(int r=0;r<TOP;r++){values[r]=-INFINITY;top[r]=-1;}
    for(int id=0;id<N;id++){
        float v=logits[id];
        if(!isfinite(v))return EDOM;
        if(v<=values[TOP-1])continue;
        int j=TOP-1;
        for(;j && v>values[j-1];--j){values[j]=values[j-1];top[j]=top[j-1];}
        top[j]=id;values[j]=v;
    }
    a->learning=learning;a->count=0;a->active=1;
    float span=fmaxf(0.05f,values[0]-values[TOP-1]);
    int prior=0;
    for(int rank=0;rank<TOP;rank++){
        int id=top[rank];
        if(l->slot[id]>=0)continue;
        Candidate *c=&a->items[a->count++];
        c->id=id;c->rank=rank;c->issued=0;
        c->baseline=rank<width && prior<WIDTH;
        prior+=c->baseline;
        c->x[0]=1;
        c->x[1]=(rank-5)*0.2f;
        c->x[2]=(values[rank]-values[7])/span;
        c->x[3]=clip((values[rank]-values[7])*0.5f);
        c->x[4]=(values[7]-values[8])/span;
        float z=(width-0.5f-rank)*0.43f;
        c->p0=sigmoid(z);
        z+=a->expert[id];
        for(int j=0;j<D;j++) z+=a->weights[j]*c->x[j];
        c->p=sigmoid(z);
    }
    uint32_t ids[WIDTH];int k=0;
    while(k<WIDTH){
        Candidate *best=NULL;
        for(int j=0;j<a->count;j++){
            Candidate *c=&a->items[j];
            if(!c->issued && c->p>=0.5f && (!best || best->p<c->p))best=c;
        }
        if(!best)break;
        best->issued=1;ids[k++]=best->id;
    }
    return k?forecast(l,ids,k):0;
}

static void feedback(Learner *a,const uint32_t *ids,int n){
    if(!a->active)return;
    float grad[D]={0};
    a->steps++;
    for(int i=0;i<a->count;i++){
        Candidate *c=&a->items[i];
        int y=0;
        for(int j=0;j<n;j++) y|=((int)ids[j]==c->id);
        float err=y-c->p, base=y-c->p0;
        a->examples++;a->actual_loss+=err*err;a->prior_loss+=base*base;
        a->reads+=c->issued;a->hits+=c->issued*y;
        a->prior_reads+=c->baseline;a->prior_hits+=c->baseline*y;
        a->changed+=(c->issued!=c->baseline);
        if(a->learning){
            for(int j=0;j<D;j++)grad[j]+=err*c->x[j];
            a->expert[c->id]=clip(0.992f*a->expert[c->id]+0.11f*err);
            a->updates++;
        }
    }
    if(a->learning)for(int j=0;j<D;j++)
        a->weights[j]=clip(0.9996f*a->weights[j]+0.035f*grad[j]);
    a->active=0;
}

void inspect_layer(Layer *l,double *stats,float *state){
    Learner *a=&l->learner;
    double vals[]={a->steps,a->examples,a->actual_loss,a->prior_loss,a->reads,a->hits,
        a->prior_reads,a->prior_hits,a->changed,a->updates};
    memcpy(stats,vals,sizeof(vals));
    memcpy(state,a->weights,sizeof(a->weights));
    memcpy(state+D,a->expert,sizeof(a->expert));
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
    feedback(&l->learner,ids,n);
    for(int i=0;i<n;i++)out[i]=l->slot[ids[i]];
    return 0;
}
