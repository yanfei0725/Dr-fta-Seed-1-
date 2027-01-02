// E4 CFD held-out counterfactual probe (read-only): tests whether fact-conditioned answer prediction
// generalizes to unseen person/city/template combinations, both in-distribution and on the P5 probe.
#include "../../tools/common/sxpl_tool_common.hpp"
#include <cstdlib>
#include <cstdint>
#include <sstream>
#include <algorithm>
#include <cmath>
#include <fstream>

using namespace sxpl;

struct KV {
    std::map<std::string, std::string> m;
    KV(int argc, char** argv) { for (int i = 1; i < argc; ++i) { std::string s(argv[i]); auto e = s.find('='); if (e != std::string::npos) m[s.substr(0,e)] = s.substr(e+1); } }
    std::string gs(const std::string& k, const std::string& d="") const { auto it=m.find(k); return it==m.end()?d:it->second; }
};
static std::vector<int> pi(const std::string& s) { std::vector<int> o; std::stringstream ss(s); std::string q; while (std::getline(ss,q,',')) if(!q.empty()) o.push_back(std::atoi(q.c_str())); return o; }
static uint64_t whash(Backend* b, TensorPool& pool) {
    uint64_t h=1469598103934665603ull;
    for (auto* p: pool.params()) { auto v=b->to_host_vec<float>(Tensor(p->w_f32,DType::F32,{p->numel})); for(float x:v){uint32_t u;std::memcpy(&u,&x,4);h^=u;h*=1099511628211ull;} }
    return h;
}
static float bf16u(uint16_t u) { uint32_t v=((uint32_t)u)<<16; float f; std::memcpy(&f,&v,4); return f; }

int main(int argc, char** argv) {
    std::setvbuf(stdout,nullptr,_IONBF,0);
    try {
        KV args(argc,argv);
        std::string ckpt=args.gs("ckpt"), out=args.gs("out"), pa=args.gs("pa"), pb=args.gs("pb");
        if (ckpt.empty()||out.empty()||pa.empty()||pb.empty()) throw std::runtime_error("ckpt/out/pa/pb required");
        std::vector<int> ta=pi(pa), tb=pi(pb);
        int L=(int)ta.size(), id_bj=5433, id_sh=7020;
        HipBackend hb; Backend* b=&hb;
        ModelConfig cfg; SXPLModel sx; sx.init(b,cfg,20261214,true);
        sx.configure_arenas(512ULL<<20,128ULL<<20,2ULL<<30,256ULL<<20);
        load_sxw(ckpt,b,sx.pool); sx.pool.refresh_bf16_shadows(b);
        NativeGenerator gen; gen.init(b,sx);
        Tokenizer tok; tok.load("K:/SXPL4D/tokenizer/sxpl_bpe.txt");
        uint64_t wh0=whash(b,sx.pool);

        int S=cfg.chunk_size, V=cfg.vocab, nch=(L+S-1)/S, ap=L-2, ac=ap/S, as_=ap%S;
        auto logits_at = [&](const std::vector<int>& seq) {
            gen.reset_state(b,sx);
            for(int c=0;c<ac;++c){ std::vector<int32_t> buf(S,4); for(int s=0;s<S;++s){int i=c*S+s; if(i<(int)seq.size()) buf[s]=seq[i];} gen.commit_chunk(b,sx,buf); }
            std::vector<int32_t> buf(S,4); for(int s=0;s<S;++s){int i=ac*S+s; if(i<(int)seq.size()) buf[s]=seq[i];}
            for(int s=as_+2;s<S;++s) buf[s]=4;
            auto lg=gen.partial_chunk_logits(b,sx,buf,as_+1);
            if ((int)lg.size() < V) throw std::runtime_error("short logits");
            return std::vector<float>(lg.end()-V, lg.end()); // last computed position = as_
        };
        auto prob = [&](const std::vector<float>& lg, int id) {
            float mx=-1e30f; for(float x:lg) mx=fmaxf(mx,x);
            double s=0; for(float x:lg) s+=std::exp(x-mx);
            return std::exp(lg[id]-mx)/s;
        };
        auto lA=logits_at(ta), lB=logits_at(tb);
        double dA=(double)lA[id_bj]-(double)lA[id_sh], dB=(double)lB[id_bj]-(double)lB[id_sh];

        // Held-out CFD templates: unseen names/cities, exact token-level counterfactual swap.
        std::vector<std::string> cityp = {"北京","上海","广州","深圳","成都","杭州","南京","武汉"};
        std::vector<int> cityid;
        for (auto& c: cityp) { auto v=tok.encode_u16(c); if (v.size()==1) cityid.push_back((int)v[0]); }
        auto fill=tok.encode_u16("记录：本段文字用于提供足够的上下文长度，以便检验后续问题能否从先前叙述中检索到对应事实。\n");
        std::vector<std::pair<std::string,std::string>> held = {{"阿明","阿华"},{"小赵","小钱"},{"陈一","李二"}};
        double held_correct=0, held_total=0, held_margin=0;
        int held_n=0;
        for (size_t ci=0; ci+1<cityid.size(); ci+=2) for (auto& nm: held) {
            int cA=cityid[ci], cB=cityid[ci+1];
            std::vector<uint16_t> pre={5};
            int target = L-3-(int)tok.encode_u16(nm.first+"住在").size()-(int)tok.encode_u16("。\n问："+nm.first+"住在哪里？").size()-1;
            while ((int)pre.size() < target) {
                size_t rem = (size_t)(target - (int)pre.size());
                pre.insert(pre.end(), fill.begin(), fill.begin() + std::min(rem, fill.size()));
            }
            auto tp=tok.encode_u16(nm.first+"住在"), ts=tok.encode_u16("。\n问："+nm.first+"住在哪里？");
            std::vector<int> sa(pre.begin(),pre.end()), sb(pre.begin(),pre.end());
            sa.insert(sa.end(),tp.begin(),tp.end()); sb.insert(sb.end(),tp.begin(),tp.end());
            sa.push_back(cA); sb.push_back(cB);
            sa.insert(sa.end(),ts.begin(),ts.end()); sb.insert(sb.end(),ts.begin(),ts.end());
            sa.push_back(6); sa.push_back(11); sa.push_back(cA);
            sb.push_back(6); sb.push_back(11); sb.push_back(cB);
            if ((int)sa.size()!=L || (int)sb.size()!=L) continue;
            auto la=logits_at(sa), lb=logits_at(sb);
            double pA_given_A=prob(la,cA), pA_given_B=prob(lb,cA);
            double pB_given_B=prob(lb,cB), pB_given_A=prob(la,cB);
            held_correct += (pA_given_A>pA_given_B?1:0) + (pB_given_B>pB_given_A?1:0);
            held_total += 2;
            held_margin += std::log(pA_given_A+1e-9)-std::log(pA_given_B+1e-9)
                         + std::log(pB_given_B+1e-9)-std::log(pB_given_A+1e-9);
            ++held_n;
        }
        uint64_t wh1=whash(b,sx.pool);
        std::ofstream fo(out);
        fo << "{\"ckpt\":\"" << ckpt << "\",\"whash\":\"" << std::hex << wh0 << "\",\"readonly_ok\":"
           << (wh0==wh1?"true":"false") << std::dec << ",\"p5_delta_A\":" << dA << ",\"p5_delta_B\":" << dB
           << ",\"p5_pA_bj\":\"" << std::to_string(prob(lA,id_bj)) << "\",\"p5_pB_bj\":\"" << std::to_string(prob(lB,id_bj)) << "\""
           << ",\"held_pairs\":" << held_n << ",\"held_cond_acc\":" << (held_total>0?held_correct/held_total:0)
           << ",\"held_logmargin_sum\":" << held_margin << "}\n";
        printf("[e4-probe] READONLY=%s p5_delta_A=%.4f p5_delta_B=%.4f held_pairs=%d held_cond_acc=%.3f held_logmargin=%.3f\n",
               wh0==wh1?"OK":"FAIL", dA, dB, held_n, held_total>0?held_correct/held_total:0.0, held_margin);
        gen.release(b);
        return 0;
    } catch (const std::exception& e) { fprintf(stderr,"[e4-probe] ERROR: %s\n",e.what()); return 1; }
}
