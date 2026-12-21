// White-box checks. The production library exposes no way to inject a reward.
#include "reward.c"
#include <assert.h>
#include <stdio.h>
static void teach(Layer *l,double wait,int hit) {
    Candidate *c=l->learner.items;
    l->learner.active=1;l->learner.count=1;
    *c=(Candidate){.id=4,.issued=1,.p=0.55f};
    uint32_t actual=hit?4:9;
    uint64_t stat[7]={1,1,wait,1,hit,0,wait};
    outcome(l,&actual,1,stat,0);
    l->learner.active=0;
}
static void value_test(void){
    Layer a={0},b={0},c={0};
    Layer *v[]={&a,&b,&c};
    for(int i=0;i<3;i++){
        v[i]->policy.enabled=1;v[i]->policy.demand=200000;
    }
    for(int i=0;i<80;i++){
        teach(&a,0,1);teach(&b,450000,1);teach(&c,0,0);
    }
    assert(a.policy.value[5]>0 && b.policy.value[5]<0 && c.policy.value[5]<0);
    // Identical hit labels, opposite decisions once real join delays change.
    assert(accept(&a,a.learner.items) && !accept(&b,b.learner.items));
    assert(!accept(&c,c.learner.items));
    for(int i=0;i<80;i++)teach(&b,0,1);
    assert(accept(&b,b.learner.items));
    uint64_t stats[]={8,2,160000,0,0,0,0};
    a.learner.active=1;a.learner.count=0;
    outcome(&a,NULL,0,stats,2);
    assert(a.policy.demand==194000);
}
static void count_test(void){
    Layer data[40]={0}, *ls[40];
    for(int i=0;i<40;i++){
        ls[i]=&data[i];Layer *l=ls[i];
        l->index=i;l->capacity=l->policy.base=86;
        for(int j=0;j<86;j++)l->policy.free_slot[j]=86*i+j;
    }
    ls[2]->pending=1;assert(balance(ls,40)==-EBUSY);ls[2]->pending=0;
    for(int i=0;i<200;i++){
        for(int j=1;j<40;j++){
            ls[j]->policy.credit=1000000*((i+j)%5);
            ls[j]->policy.lost=500000*((j+3*i)%7);
        }
        assert(balance(ls,40)>0);
        int seen[3440]={0},cnt=0;
        for(int j=0;j<40;j++){
            Layer *l=ls[j];
            assert(l->capacity>=70 && l->capacity<=102);
            for(int k=0;k<l->capacity;k++){
                int idx=l->policy.free_slot[k];
                assert(idx>=0 && idx<3440 && !seen[idx]);
                seen[idx]=1;cnt++;
            }
        }
        assert(cnt==3440);
    }
}
int main(void){value_test();count_test();puts("C policy and slot conservation passed");}
