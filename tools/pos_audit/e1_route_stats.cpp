// E1 DAR routing diagnostics (read-only): AGE score distribution, coverage, entropy,
// top-A frequency, and fact A/B routing sensitivity on deterministic probes.
#include "../../tools/common/sxpl_tool_common.hpp"
#include <cstdlib>
#include <sstream>
#include <algorithm>
#include <cmath>

using namespace sxpl;

struct KV { std::map<std::string,std::string> m; KV(int argc,char**argv){for(int i=1;i<argc;++i){std::string s(argv[i]);auto e=s.find('=');if(e!=std::string::npos)m[s.substr(0,e)]=s.substr(e+1);}} std::string gs(const std::string&k,const std::string&d="")const{auto it=m.find(k);return it==m.end()?d:it->second;} };
static std::vector<int> pi(const std::string& s) { std::vector<int> o; std::stringstream ss(s); std::string q; while(std::getline(ss,q,',')) if(!q.empty()) o.push_back(std::atoi(q.c_str())); return o; }
static uint64_t whash(Backend* b, TensorPool& pool, double& sum) {
    uint64_t h=1469598103934665603ull; sum=0;
    for (auto* p: pool.params()) { auto v=b->to_host_vec<float>(Tensor(p->w_f32,DType::F32,{p->numel})); for(float x:v){sum+=x;uint32_t u;std::memcpy(&u,&x,4);h^=u;h*=1099511628211ull;} }
    return h;
}

int main(int argc, char** argv) {
    std::setvbuf(stdout,nullptr,_IONBF,0);
    try {
        KV args(argc,argv);
        std::string ckpt=args.gs("ckpt"), out=args.gs("out");
        std::vector<int> ta=pi(args.gs("pa")), tb=pi(args.gs("pb"));
        if (ckpt.empty()||out.empty()||ta.empty()||ta.size()!=tb.size()) throw std::runtime_error("ckpt/out/pa/pb required");
        HipBackend hb; Backend* b=&hb; ModelConfig cfg;
        SXPLModel sx; sx.init(b,cfg,20261214,true);
        sx.configure_arenas(512ULL<<20,128ULL<<20,2ULL<<30,256ULL<<20);
        load_sxw(ckpt,b,sx.pool); sx.pool.refresh_bf16_shadows(b);
        NativeGenerator gen; gen.init(b,sx);
        double ws=0; uint64_t wh=whash(b,sx.pool,ws);
        int N=sx.cur_N, A=cfg.active_nodes, S=cfg.chunk_size, Ds=cfg.state_width, Hh=cfg.d_age_hid;
        auto rd=[&](const char* nm,int64_t n){ auto*p=sx.pool.find(nm); return b->to_host_vec<float>(Tensor(p->w_f32,DType::F32,{n})); };
        auto w1=rd("w_age1",(int64_t)Hh*Ds), b1=rd("b_age1",Hh), w2=rd("w_age2",Hh), b2=rd("b_age2",1);
        auto chunk_buf=[&](const std::vector<int>& seq,int c){ std::vector<int32_t> v(S,4); for(int s=0;s<S;++s){int i=c*S+s;if(i<(int)seq.size())v[s]=seq[i];} return v; };
        auto route_of=[&](const std::vector<int>& seq){
            gen.reset_state(b,sx);
            int nch=(int)((seq.size()+S-1)/S);
            std::vector<std::vector<float>> all_p;
            for(int c=0;c<nch;++c){
                auto hb16=b->to_host_vec<uint16_t>(gen.H_s);
                std::vector<float> H(hb16.size());
                for(size_t i=0;i<hb16.size();++i){uint32_t u=(uint32_t)hb16[i]<<16;std::memcpy(&H[i],&u,4);}
                std::vector<float> sc(N,0.f);
                for(int i=0;i<N;++i){
                    float a=0;
                    for(int h=0;h<Hh;++h){ float z=b1[h]; for(int d=0;d<Ds;++d) z+=w1[(size_t)h*Ds+d]*H[(size_t)i*Ds+d]; a+=(z>0?z:0.f)*w2[h]; }
                    sc[i]=a+b2[0];
                }
                float mx=-1e30f; for(float v:sc) mx=std::max(mx,v);
                double sm=0; std::vector<float> p(N); for(int i=0;i<N;++i){p[i]=(float)std::exp(sc[i]-mx);sm+=p[i];}
                double ent=0; for(int i=0;i<N;++i){p[i]=(float)(p[i]/sm);ent-=p[i]*std::log(std::max((double)p[i],1e-12));}
                std::vector<int> ord(N); std::iota(ord.begin(),ord.end(),0);
                std::sort(ord.begin(),ord.end(),[&](int x,int y){return sc[x]>sc[y];});
                double topA_mass=0; for(int k=0;k<A;++k) topA_mass+=p[ord[k]];
                int cov=0; for(int i=0;i<N;++i) if(p[i]>1.0f/N) ++cov;
                printf("[route] c=%d entropy=%.4f (max=%.4f) topA_mass=%.4f cov_above_uniform=%d/%d top5=%d,%d,%d,%d,%d\n",
                       c,ent,std::log((double)N),topA_mass,cov,N,ord[0],ord[1],ord[2],ord[3],ord[4]);
                all_p.push_back(p);
                gen.commit_chunk(b,sx,chunk_buf(seq,c));
            }
            return all_p;
        };
        auto pa=route_of(ta), pb=route_of(tb);
        double max_l1=0, mean_l1=0; int n=0;
        for(size_t c=0;c<std::min(pa.size(),pb.size());++c){
            double l1=0; for(int i=0;i<N;++i) l1+=std::fabs(pa[c][i]-pb[c][i]);
            max_l1=std::max(max_l1,l1); mean_l1+=l1; ++n;
        }
        double ws1=0; uint64_t wh1=whash(b,sx.pool,ws1);
        if(wh!=wh1||ws!=ws1) throw std::runtime_error("READONLY VIOLATION");
        printf("[route] READONLY_OK whash=%llu fact_AB_max_L1=%.6f mean_L1=%.6f\n",
               (unsigned long long)wh1,max_l1,n?mean_l1/n:0.0);
        std::ofstream f(out);
        f << "{\"ckpt\":\"" << jesc(ckpt) << "\",\"whash\":\"" << wh1
          << "\",\"fact_AB_max_L1\":\"" << max_l1 << "\",\"fact_AB_mean_L1\":\"" << (n?mean_l1/n:0.0)
          << "\",\"readonly_ok\":true}\n";
        return 0;
    } catch(const std::exception& ex){ printf("[route] ERROR: %s\n",ex.what()); return 1; }
}
