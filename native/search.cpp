// C ABI for a PUCT implementation with an external policy/value evaluator.
#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>
#include <cstdint>
#include <chrono>
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

using Eval = int (*)(const int*, int, int, double*, double*);
struct Position {
    int n,k,player,last;
    std::vector<int> b;
    int outcome() const {
        if(last>=0){
            const int r=last/n,c=last%n,p=b[last];
            constexpr int dirs[4][2]={{1,0},{0,1},{1,1},{1,-1}};
            for(auto& d:dirs){
                int count=1;
                for(int sign:{-1,1}){
                    int i=r+sign*d[0],j=c+sign*d[1];
                    while(i>=0&&i<n&&j>=0&&j<n&&b[i*n+j]==p){
                        ++count;i+=sign*d[0];j+=sign*d[1];
                    }
                }
                if(count>=k)return p;
            }
        }
        return std::find(b.begin(),b.end(),0)==b.end()?0:2;
    }
    void play(int a){b[a]=player;player=-player;last=a;}
};
struct Node;
struct Edge {
    int action,n=0;
    double prior,w=0;
    std::unique_ptr<Node> child;
};
struct Node {std::vector<Edge> edges;bool expanded=false;};
static bool expand(Node& node,const Position& s,Eval eval,double& v){
    std::vector<double> p(s.b.size());
    if(eval(s.b.data(),s.player,s.last,p.data(),&v)!=0||!std::isfinite(v)||std::abs(v)>1)return false;
    double sum=0;int count=0;
    for(size_t i=0;i<p.size();++i)if(s.b[i]==0){
        if(!std::isfinite(p[i])||p[i]<0)return false;
        sum+=p[i];++count;
    }
    if(!std::isfinite(sum)||!count)return false;
    for(size_t i=0;i<p.size();++i)if(s.b[i]==0)
        node.edges.push_back({static_cast<int>(i),0,sum?p[i]/sum:1.0/count,0,nullptr});
    node.expanded=true;return true;
}
static int search_impl(const int* board,int size,int k,int player,int last,
                                 int simulations,double c,Eval eval,double* out,double ms){
    try{
        if(!board||!eval||!out||size<2||size>64||k<2||k>size||simulations<1||!std::isfinite(c)||c<0||last< -1||last>=size*size||std::abs(player)!=1)return 1;
        Position start{size,k,player,last,std::vector<int>(board,board+size*size)};
        if(start.outcome()!=2)return 1;
        const auto start_time=std::chrono::steady_clock::now();
        Node root;double v;
        if(!expand(root,start,eval,v))return 2;
        int completed=0;
        for(int i=0;i<simulations;++i){
            if(ms>0 && i>0 && std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start_time).count()>=ms)break;
            ++completed;
            Position s=start;
            Node* node=&root;
            std::vector<Edge*> path;
            while(node->expanded&&!node->edges.empty()){
                int total=0;for(auto& e:node->edges)total+=e.n;
                double scale=std::sqrt(1.0+total);
                auto score=[&](const Edge& e){return e.w/std::max(1,e.n)+c*e.prior*scale/(1+e.n);};
                Edge* best=&node->edges.front();
                for(auto& e:node->edges)if(score(e)>score(*best))best=&e;
                path.push_back(best);s.play(best->action);
                if(!best->child)best->child=std::make_unique<Node>();
                node=best->child.get();
            }
            int result=s.outcome();
            if(result!=2)v=result*s.player;
            else if(!expand(*node,s,eval,v))return 2;
            for(auto it=path.rbegin();it!=path.rend();++it){v=-v;++(*it)->n;(*it)->w+=v;}
        }
        std::fill(out,out+size*size,0);
        for(auto& e:root.edges)out[e.action]=double(e.n)/completed;
        return 0;
    }catch(...){return 3;}
}

extern "C" EXPORT int spl_search(const int* board,int size,int k,int player,int last,
 int simulations,double c,Eval eval,double* out){
    return search_impl(board,size,k,player,last,simulations,c,eval,out,0);
}
extern "C" EXPORT int spl_search_timed(const int* board,int size,int k,int player,int last,
 int simulations,double c,Eval eval,double* out,double ms){
    if(!std::isfinite(ms)||ms<=0)return 1;
    return search_impl(board,size,k,player,last,simulations,c,eval,out,ms);
}

// One leaf per independent root per iteration; callback processes all leaves.
using BatchEval=int (*)(int,const int*,const int*,const int*,double*,double*);
static bool expand_from(Node& node,const Position& s,const double* p){
    double sum=0;int count=0;
    for(size_t i=0;i<s.b.size();++i)if(s.b[i]==0){
        if(!std::isfinite(p[i])||p[i]<0)return false;
        sum+=p[i];++count;
    }
    if(!count||!std::isfinite(sum))return false;
    for(size_t i=0;i<s.b.size();++i)if(s.b[i]==0)
        node.edges.push_back({static_cast<int>(i),0,sum?p[i]/sum:1.0/count,0,nullptr});
    node.expanded=true;return true;
}
extern "C" EXPORT int spl_batch_search(int count,const int* boards,int size,int k,
 const int* players,const int* lasts,int simulations,double c,BatchEval eval,double* out){
    try{
        if(count<1||count>4096||!boards||!players||!lasts||!eval||!out||size<2||size>64||k<2||k>size||simulations<1||!std::isfinite(c)||c<0)return 1;
        int cells=size*size;
        std::vector<Position> starts;
        std::vector<Node> roots(count);
        for(int i=0;i<count;++i){
            if(std::abs(players[i])!=1||lasts[i]<-1||lasts[i]>=cells)return 1;
            starts.push_back({size,k,players[i],lasts[i],std::vector<int>(boards+i*cells,boards+(i+1)*cells)});
            if(starts.back().outcome()!=2)return 1;
        }
        for(int step=-1;step<simulations;++step){
            std::vector<Position> positions=starts;
            std::vector<std::vector<Edge*>> paths(count);
            std::vector<Node*> pending;
            std::vector<int> indices,flat,ps,ls;
            std::vector<double> values(count);
            for(int i=0;i<count;++i){
                auto& s=positions[i];Node* node=&roots[i];
                if(step>=0)while(node->expanded&&!node->edges.empty()){
                    int total=0;for(auto& e:node->edges)total+=e.n;
                    double scale=std::sqrt(1.0+total);
                    auto score=[&](const Edge& e){return e.w/std::max(1,e.n)+c*e.prior*scale/(1+e.n);};
                    Edge* best=&node->edges.front();
                    for(auto& e:node->edges)if(score(e)>score(*best))best=&e;
                    paths[i].push_back(best);s.play(best->action);
                    if(!best->child)best->child=std::make_unique<Node>();
                    node=best->child.get();
                }
                int result=s.outcome();
                if(result!=2)values[i]=result*s.player;
                else{
                    pending.push_back(node);indices.push_back(i);
                    flat.insert(flat.end(),s.b.begin(),s.b.end());ps.push_back(s.player);ls.push_back(s.last);
                }
            }
            if(!pending.empty()){
                std::vector<double> priors(pending.size()*cells),v(pending.size());
                if(eval(static_cast<int>(pending.size()),flat.data(),ps.data(),ls.data(),priors.data(),v.data()))return 2;
                for(size_t j=0;j<pending.size();++j){
                    if(!std::isfinite(v[j])||std::abs(v[j])>1||!expand_from(*pending[j],positions[indices[j]],priors.data()+j*cells))return 2;
                    values[indices[j]]=v[j];
                }
            }
            if(step>=0)for(int i=0;i<count;++i){
                double v=values[i];
                for(auto it=paths[i].rbegin();it!=paths[i].rend();++it){v=-v;++(*it)->n;(*it)->w+=v;}
            }
        }
        std::fill(out,out+count*cells,0);
        for(int i=0;i<count;++i)for(auto& e:roots[i].edges)out[i*cells+e.action]=double(e.n)/simulations;
        return 0;
    }catch(...){return 3;}
}
