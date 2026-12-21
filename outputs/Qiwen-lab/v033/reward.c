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
    int id, rank, baseline, issued, allow, standard;
    float x[D], p0, p;
} Candidate;
typedef struct {
    Candidate items[TOP];
    int count, active, learning;
    float weights[D], expert[N];
    double steps, examples, actual_loss, prior_loss, prior_reads, prior_hits;
    double reads, hits, changed, updates;
} Learner;

// Each bucket estimates the utility of reading a single candidate. Units: ns.
// Reads which never become useful are charged a fraction of their service time.
enum { BINS=10, TAIL=8 };
typedef struct {
    double value[BINS], samples[BINS], demand, saved, cost, join, decisions;
    double probes, promoted, skipped, credit, lost, in, out, ghost_hits, tail_hits;
    int free_slot[N], ghost[TAIL], clock, base, enabled, steps;
} Policy;

struct Layer {
    Policy policy;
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
    Policy *p=&l->policy;
    p->demand=240000;
    p->base=capacity;
    for(int j=0;j<TAIL;j++)p->ghost[j]=-1;
    for(int j=0;j<capacity;j++)p->free_slot[j]=j;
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


// Called once, before any I/O. Layer buffers alias one global MLX allocation.
int attach(Layer *l,int offset,int extent,int enabled){
    if(!l || offset<0 || extent<0 || offset>extent-l->capacity-WIDTH ||
       l->used || l->pending || l->learner.active) return EINVAL;
    for(int j=0;j<l->capacity;j++)l->policy.free_slot[j]=offset+j;
    for(int j=0;j<WIDTH;j++)l->prep[j].dst=offset+l->capacity+j;
    l->policy.enabled=enabled;
    return 0;
}

static int bucket(float p){return (int)fminf(9,p*10);}

// Measured cost from this completed route. No lookahead. Limit the influence
// of isolated OS stalls on future decisions, not on reported latencies.
static void outcome(Layer *l,const uint32_t *ids,int n,const uint64_t *st,int demand){
    Policy *p=&l->policy;
    Learner *a=&l->learner;
    if(!a->active)return;
    double price=p->demand;
    for(int i=0;i<a->count;i++){
        Candidate *c=&a->items[i];
        if(!c->issued)continue;
        int y=0;
        for(int j=0;j<n;j++)y|=(ids[j]==(uint32_t)c->id);
        double wait=(double)st[6]/st[3];
        double benefit=y?price:0;
        double waste=y?0:price*0.68;
        double utility=benefit-waste-fmin(wait,3*price);
        int b=bucket(c->p);
        p->samples[b]++;
        p->value[b]+=0.08*(utility-p->value[b]);
        p->saved+=benefit;p->cost+=waste;p->join+=wait;p->decisions++;
    }
    if(demand){
        double per=(double)(st[2]-st[6])/demand;
        p->demand+=0.05*(fmax(10000,fmin(per,1500000))-price);
    }
    p->steps++;
}

// Give a calibrated prior a small persistent vote, and occasionally sample a
// previously rejected candidate so that negative feedback can be reversed.
static int accept(Layer *l,Candidate *c){
    Policy *p=&l->policy;
    if(!p->enabled)return c->p>=0.5f;
    int b=bucket(c->p);
    double prior=(2*c->p-1)*p->demand;
    double blend=fmin(p->samples[b]/16.,0.78);
    double v=(1-blend)*prior+blend*p->value[b];
    if(c->p>=0.32f && v>0.0)return 1;
    if(c->p>=0.32f && ((unsigned)(p->steps*31+c->id*17+l->index)%37)==0){
        p->probes++;return 1;
    }
    return 0;
}
static void evicted(Layer *l,int old){
    Policy *p=&l->policy;
    p->ghost[p->clock++%TAIL]=old;
}
static void reuse(Layer *l,int id){
    Policy *p=&l->policy;
    if(l->slot[id]<0){
        for(int j=0;j<TAIL;j++)if(p->ghost[j]==id){
            p->ghost[j]=-1;
            if(l->learner.active){p->credit+=p->demand;p->ghost_hits++;}
        }
    }else if(l->learner.active && l->used==l->capacity){
        for(int j=0;j<TAIL && j<l->used;j++)if(l->lru[j]==id){
            p->lost+=p->demand;p->tail_hits++;break;
        }
    }
}
// Called only between completed token forwards. An evicted physical slot
// changes ownership; the old bytes are never read before a new demand load.
int move_slot(Layer *a,Layer *b){
    if(!a || !b || a==b || a->failed || b->failed ||
       a->capacity<=64 || b->capacity>=N || a->fd!=b->fd)return EINVAL;
    for(int i=0;i<FIELDS;i++)if(a->data[i]!=b->data[i])return EINVAL;
    if(a->pending || b->pending || a->learner.active || b->learner.active)return EBUSY;
    int slot;
    if(a->used==a->capacity){
        int old=a->lru[0];slot=a->slot[old];a->slot[old]=-1;
        memmove(a->lru,a->lru+1,(--a->used)*sizeof(int));evicted(a,old);
    }else slot=a->policy.free_slot[a->capacity-1];
    a->capacity--;b->policy.free_slot[b->capacity++]=slot;
    a->policy.out++;b->policy.in++;
    return 0;
}
int balance(Layer **layers,int count){
    if(!layers || count!=40)return -EINVAL;
    int moves=0,changed[40]={0};
    for(int i=0;i<count;i++){
        Layer *l=layers[i];
        if(!l || l->failed || l->pending || l->learner.active)return -EBUSY;
    }
    // Two-slot increments. Limit each layer to +/-16 slots from its prior.
    for(int n=0;n<4;n++){
        int src=-1,dst=-1;double low=INFINITY,high=0;
        for(int i=1;i<count;i++){
            Layer *l=layers[i];Policy *p=&l->policy;
            if(!changed[i] && l->capacity<=p->base+14 && l->capacity<=N-2 &&
               p->credit>high){high=p->credit;dst=i;}
        }
        if(dst<0)break;
        for(int i=1;i<count;i++){
            Layer *l=layers[i];Policy *p=&l->policy;
            if(!changed[i] && i!=dst && l->capacity>=66 &&
               l->capacity>=p->base-14 && p->lost<low){low=p->lost;src=i;}
        }
        if(src<0 || high<=low*1.25+300000)break;
        for(int j=0;j<2;j++){
            int e=move_slot(layers[src],layers[dst]);if(e)return -e;moves++;
        }
        changed[src]=changed[dst]=1;
    }
    for(int i=0;i<count;i++){
        Policy *p=&layers[i]->policy;
        double decay=changed[i]?0:0.5;
        p->credit*=decay;p->lost*=decay;
    }
    return moves;
}
void policy_stats(Layer *l,double *out){
    Policy *p=&l->policy;
    double x[]={l->capacity,p->demand,p->saved,p->cost,p->join,p->decisions,
       p->probes,p->promoted,p->skipped,p->in,p->out,p->ghost_hits,p->tail_hits};
    memcpy(out,x,sizeof(x));memcpy(out+13,p->value,sizeof(p->value));
    memcpy(out+23,p->samples,sizeof(p->samples));
}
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
    for(int j=0;j<a->count;j++){
        Candidate *c=&a->items[j];c->allow=accept(l,c);
        int before=0;
        for(int i=0;i<a->count;i++)before+=a->items[i].p>c->p || (a->items[i].p==c->p && i<j);
        c->standard=c->p>=0.5f && before<WIDTH;
    }
    uint32_t ids[WIDTH];int k=0;
    while(k<WIDTH){
        Candidate *best=NULL;
        for(int j=0;j<a->count;j++){
            Candidate *c=&a->items[j];
            if(!c->issued && c->allow && (!best || best->p<c->p))best=c;
        }
        if(!best)break;
        best->issued=1;ids[k++]=best->id;
    }
    for(int j=0;j<a->count;j++){
        Candidate *c=&a->items[j];
        l->policy.promoted+=c->issued && !c->standard;
        l->policy.skipped+=!c->issued && c->standard;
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
        seen[k]=0;reuse(l,k);
        if(l->slot[k]<0){missing[m++]=k;continue;}
        int j=l->used-1;
        while(j>=0 && l->lru[j]!=k)j--;
        if(j<0){l->failed=1;return EIO;}
        memmove(l->lru+j,l->lru+j+1,(l->used-1-j)*sizeof(int));
        l->lru[l->used-1]=k;
    }
    Batch b={.count=0};
    for(int i=0;i<m;i++){
        int id=missing[i],s;
        if(l->used==l->capacity){
            int old=l->lru[0];
            s=l->slot[old];l->slot[old]=-1;evicted(l,old);
            --l->used;
            memmove(l->lru,l->lru+1,l->used*sizeof(int));
        }else s=l->policy.free_slot[l->used];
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
    outcome(l,ids,n,st,b.count);
    feedback(&l->learner,ids,n);
    for(int i=0;i<n;i++)out[i]=l->slot[ids[i]];
    return 0;
}
