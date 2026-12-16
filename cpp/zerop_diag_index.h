#pragma once

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

constexpr int DIAG_NULL_BLOCKS = 16;

static inline uint64_t diag_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}
static std::vector<uint32_t> diag_make_sign_bits(uint64_t seed, int d) {
    const int words = (d == 512 ? 16 : 8);
    std::vector<uint32_t> bits(1100u * words, 0u);
    for (int k = 0; k < 1100; k++) {
        for (int c = 0; c < words * 32; c++) {
            const uint64_t counter = (uint64_t)k * 256u +
                (c < 256 ? (uint64_t)c : 0x51200000ull + (uint64_t)(c - 256));
            const uint64_t h = diag_splitmix64(seed ^ counter);
            if (h >> 63) bits[(size_t)k * words + (c >> 5)] |= 1u << (c & 31);
        }
    }
    return bits;
}
static inline uint32_t diag_window_count(uint32_t L, int w, int stride, bool alignable) {
    if (!alignable || L == 0) return 0;
    if (L < (uint32_t)w) return 1;
    return (L - (uint32_t)w) / (uint32_t)stride + 1u;
}

template<class DB, class Options>
std::vector<uint32_t> diag_select_null_domains(const DB& tdb, const Options& opt) {
    std::vector<uint32_t> out;
    if (!opt.diag_null_list.empty()) {
        std::ifstream in(opt.diag_null_list);
        if (!in) throw std::runtime_error("cannot open --diag-null-list '" + opt.diag_null_list + "'");
        std::vector<uint8_t> seen(tdb.hdr->n_doms, 0);
        std::string tok;
        while (in >> tok) {
            int id = tdb.find_name(tok.data(), tok.size());
            uint32_t numeric = 0;
            const auto parsed = std::from_chars(tok.data(), tok.data() + tok.size(), numeric);
            if (id < 0 && parsed.ec == std::errc{} && parsed.ptr == tok.data() + tok.size() &&
                numeric < tdb.hdr->n_doms) id = (int)numeric;
            if (id < 0 || id >= (int)tdb.hdr->n_doms) throw std::runtime_error("--diag-null-list entry not found: " + tok);
            if ((tdb.doms[id].flags & 1u) && tdb.doms[id].L > 0 && !seen[id]) {
                seen[id] = 1;
                out.push_back((uint32_t)id);
            }
        }
        if (out.empty()) throw std::runtime_error("--diag-null-list contains no alignable targets");
        return out;
    }
    std::vector<uint32_t> alignable;
    for (uint32_t i = 0; i < tdb.hdr->n_doms; i++) {
        if ((tdb.doms[i].flags & 1u) && tdb.doms[i].L > 0) alignable.push_back(i);
    }
    if (alignable.empty()) return out;
    uint64_t N = std::min<uint64_t>((uint64_t)opt.diag_null_n, (uint64_t)alignable.size());
    out.reserve((size_t)N);
    for (uint64_t k = 0; k < N; k++) {
        uint64_t ord = ((2u * k + 1u) * (uint64_t)alignable.size()) / (2u * N);
        if (ord >= alignable.size()) ord = alignable.size() - 1;
        out.push_back(alignable[(size_t)ord]);
    }
    return out;
}

// Diag indices are little-endian. The magic encodes confidence and the version
// encodes the target binding (two independent axes):
//   DIAGIDX1 (unit confidence):     v1 = feature-bound, v2 = coordinate-bound
//   DIAGIDX2 (confidence-weighted): v2 = feature-bound, v3 = coordinate-bound
// Feature-bound indices fingerprint .meta/.feat_u8/.rscale_f32/.aa; coordinate-bound
// ones fingerprint .meta/.ca_d16|.ca/.seg_i32/.aa. DIAGIDX2 appends an 88-byte
// DiagIndexConfidence extension after the base header that binds .conf_u8 and
// locates the per-window confidence section (DI_CONF, after DI_RCP).
// The fixed header describes the deterministic build; every following section has
// an extent derived from the validated header/DB. The payload is checksummed in
// blocks so opening does not fault in packed codes.
constexpr uint64_t DIAG_INDEX_BLOCK = 8ull << 20;
enum DiagIndexSection { DI_META, DI_NULL_IDS, DI_MEAN, DI_COV, DI_CODES, DI_SCALE, DI_RCP, DI_CHECKSUMS, DI_SECTIONS };
// DI_CONF follows DI_RCP in DIAGIDX2. Keep the original on-disk offset array unchanged.
constexpr auto DI_CONF = DI_SECTIONS;

struct DiagFileStamp {
    uint64_t dev, ino, size, mtime_sec, mtime_ns, ctime_sec, ctime_ns;
};
struct DiagIndexHeader {
    char magic[8];
    uint32_t version, header_bytes, d, bits, w, stride, null_n, null_blocks;
    uint64_t seed, targets, alignable, windows, chunks, null_targets, null_windows, bytes;
    uint64_t offsets[DI_SECTIONS], db_checksum[4], boot_identity;
    DiagFileStamp db_stamp[4];
    uint64_t checksum;
};
struct DiagIndexConfidence {
    uint32_t conf_words, reserved;
    uint64_t offset, db_checksum;
    DiagFileStamp db_stamp;
    uint64_t checksum;
};
static_assert(sizeof(DiagIndexConfidence)==88, "DIAGIDX2 extension layout");

enum DiagIndexBinding { DIAG_BIND_INVALID = 0, DIAG_BIND_FEATURE = 1, DIAG_BIND_COORDINATE = 2 };

inline bool diag_index_weighted_magic(const char* magic) {
    return std::memcmp(magic, "DIAGIDX2", 8) == 0;
}
inline bool diag_index_known_magic(const char* magic) {
    return std::memcmp(magic, "DIAGIDX1", 8) == 0 || diag_index_weighted_magic(magic);
}
// Binding encoded by (magic, version); DIAG_BIND_INVALID for unknown pairs.
inline DiagIndexBinding diag_index_binding(const char* magic, uint32_t version) {
    if (std::memcmp(magic, "DIAGIDX1", 8) == 0)
        return version == 1 ? DIAG_BIND_FEATURE : version == 2 ? DIAG_BIND_COORDINATE : DIAG_BIND_INVALID;
    if (diag_index_weighted_magic(magic))
        return version == 2 ? DIAG_BIND_FEATURE : version == 3 ? DIAG_BIND_COORDINATE : DIAG_BIND_INVALID;
    return DIAG_BIND_INVALID;
}
inline uint32_t diag_index_version(bool weighted, bool coordinate) {
    return (weighted ? 2u : 1u) + (coordinate ? 1u : 0u);
}
inline const char* diag_index_magic(bool weighted) { return weighted ? "DIAGIDX2" : "DIAGIDX1"; }

inline bool diag_index_coordinate_bound(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    DiagIndexHeader header{};
    return in.read(reinterpret_cast<char*>(&header), sizeof(header)) &&
           diag_index_binding(header.magic, header.version) == DIAG_BIND_COORDINATE;
}

struct DiagIndexTarget {
    uint64_t window, chunk;
    uint32_t nwin, length, extent, reserved;
};
static_assert(sizeof(DiagIndexHeader)==440 && sizeof(DiagIndexTarget)==32, "DIAGIDX1 layout");
static_assert(sizeof(size_t)>=8 && sizeof(off_t)>=8, "DIAGIDX1 requires 64-bit file positions");

static uint64_t diag_checksum(const void* data, size_t size) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    constexpr uint64_t prime = 0x9e3779b185ebca87ull;
    uint64_t hash[4] = {prime, ~prime, 0, size};
    size_t pos = 0;
    for (; size-pos >= 32; pos+=32) {
        for (int i=0; i<4; ++i) {
            uint64_t word;
            std::memcpy(&word, bytes+pos+8*i, 8);
            hash[i] = (hash[i] ^ word) * prime;
        }
    }
    uint64_t tail = 0;
    for (; pos<size; ++pos) tail = (tail ^ bytes[pos]) * prime;
    for (uint64_t h : hash) tail = diag_splitmix64(tail ^ h);
    return tail;
}

template<class File>
DiagFileStamp diag_file_stamp(const File& file) {
    struct stat st;
    if (::fstat(file.fd,&st)!=0 || uint64_t(st.st_size)!=file.size)
        throw std::runtime_error("target DB changed while checking DIAGIDX1");
    return {uint64_t(st.st_dev),uint64_t(st.st_ino),uint64_t(st.st_size),
            uint64_t(st.st_mtim.tv_sec),uint64_t(st.st_mtim.tv_nsec),
            uint64_t(st.st_ctim.tv_sec),uint64_t(st.st_ctim.tv_nsec)};
}

static uint64_t diag_boot_identity() {
    std::ifstream boot("/proc/sys/kernel/random/boot_id");
    std::string id;
    return std::getline(boot,id)&&!id.empty()?diag_checksum(id.data(),id.size()):0;
}

// Feature binding fingerprints the stored features. Coordinate binding fingerprints
// the coordinate representation and uses the third slot for explicit segment IDs.
// Confidence (.conf_u8) is bound in the DIAGIDX2 extension, never as a base slot.
template<class DB>
auto diag_db_files(const DB& db, bool coordinate) {
    using File = decltype(db.f_meta);
    if (coordinate) {
        if (db.f_ca.fd < 0)
            throw std::runtime_error("coordinate-bound diag index requires .ca_d16 or .ca");
        return std::array<const File*, 4>{&db.f_meta, &db.f_ca, db.f_seg.fd >= 0 ? &db.f_seg : nullptr, &db.f_aa};
    }
    if (db.compact_features)
        throw std::runtime_error("feature-bound diag index requires .feat_u8 and .rscale_f32; rebuild the index on the compact gallery");
    return std::array<const File*, 4>{&db.f_meta, &db.f_feat, &db.f_rscale, &db.f_aa};
}

template<class DB>
std::array<DiagFileStamp, 4> diag_db_stamps(const DB& db, bool coordinate) {
    std::array<DiagFileStamp, 4> stamps{};
    const auto files = diag_db_files(db, coordinate);
    for (size_t i = 0; i < files.size(); ++i)
        if (files[i]) stamps[i] = diag_file_stamp(*files[i]);
    return stamps;
}
template<class Domain, class Options>
DiagIndexTarget diag_index_target(const Domain& dom, const Options& opt,
                                         uint64_t window, uint64_t chunk) {
    return {window,chunk,diag_window_count(dom.L,opt.diag_w,opt.diag_tstride,(dom.flags&1u)!=0),
            dom.L,(uint32_t)(std::max<int>(dom.L, opt.diag_w) - opt.diag_w),0};
}

// header_bytes is sizeof(DiagIndexHeader) for DIAGIDX1 and adds the 88-byte
// confidence extension for DIAGIDX2; conf.conf_words==0 means no DI_CONF section.
static void diag_index_layout(DiagIndexHeader& h, DiagIndexConfidence& conf) {
    const uint64_t sizes[] = {h.targets*sizeof(DiagIndexTarget), h.null_targets*sizeof(uint32_t),
        h.d*sizeof(double), h.d*h.d*sizeof(double), h.windows*(h.d*h.bits/8u),
        h.bits==1?0:h.windows*sizeof(float), h.bits==1?0:h.chunks*sizeof(float)};
    uint64_t pos=h.header_bytes;
    for(int i=0;i<DI_CHECKSUMS;i++){
        pos=(pos+7u)&~7ull;
        h.offsets[i]=pos;
        pos+=sizes[i];
    }
    if (conf.conf_words) {
        conf.offset=(pos+7u)&~7ull;
        pos=conf.offset+h.windows*conf.conf_words*sizeof(uint32_t);
    }
    h.offsets[DI_CHECKSUMS]=(pos+7u)&~7ull;
    uint64_t payload=h.offsets[DI_CHECKSUMS]-h.header_bytes;
    h.bytes=h.offsets[DI_CHECKSUMS]+((payload+DIAG_INDEX_BLOCK-1)/DIAG_INDEX_BLOCK)*sizeof(uint64_t);
}
static void diag_index_layout(DiagIndexHeader& h) {
    DiagIndexConfidence none{};
    diag_index_layout(h, none);
}

// Four one-byte residue weights per word (DIAGIDX2 DI_CONF rows).
static inline int diag_conf_words(int w) { return (w + 3) / 4; }

template<class File>
struct DiagIndexFile {
    File file;
    DiagIndexHeader hdr{};
    DiagIndexConfidence conf{};
    std::vector<uint8_t> verified;
    double verify_s=0.0;

    bool weighted() const { return diag_index_weighted_magic(hdr.magic); }
    // The magic, not the version, names the format.
    const char* format() const { return diag_index_magic(weighted()); }
    DiagIndexBinding binding() const { return diag_index_binding(hdr.magic, hdr.version); }
    bool coordinate_bound() const { return binding() == DIAG_BIND_COORDINATE; }
    const uint8_t* section(DiagIndexSection id) const {
        return file.data+(id==DI_CONF ? conf.offset : hdr.offsets[id]);
    }
    const DiagIndexTarget* targets() const { return reinterpret_cast<const DiagIndexTarget*>(section(DI_META)); }

    void verify_range(uint64_t offset,uint64_t bytes) {
        if(!bytes)return;
        const auto begin=std::chrono::steady_clock::now();
        uint64_t first=(offset-hdr.header_bytes)/DIAG_INDEX_BLOCK;
        uint64_t last=(offset-hdr.header_bytes+bytes-1)/DIAG_INDEX_BLOCK;
        const auto* checksums=reinterpret_cast<const uint64_t*>(section(DI_CHECKSUMS));
        for(uint64_t block=first;block<=last;block++){
            if(verified[block])continue;
            uint64_t pos=hdr.header_bytes+block*DIAG_INDEX_BLOCK;
            uint64_t n=std::min(DIAG_INDEX_BLOCK,hdr.offsets[DI_CHECKSUMS]-pos);
            if(diag_checksum(file.data+pos,n)!=checksums[block])
                throw std::runtime_error(std::string(format())+" payload checksum mismatch at block "+std::to_string(block));
            verified[block]=1;
        }
        verify_s+=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
    }

    // conf_file: the target .conf_u8 when the caller really applies confidence
    // weights to diag Stage-1, else nullptr. DIAGIDX2 is rejected without it and
    // DIAGIDX1 is rejected with it, so weighted and unit scores never mix.
    //
    // trust_sidecars: still checks the header, build flags, counts, exact sizes
    // of every bound DB file (including .conf_u8) and the full .meta checksum
    // (domain table, names, ID order), but skips the full-body checksum of the
    // other sidecars. Intended for immutable read-only mounts (e.g. a Modal
    // Volume) where boot_id differs on every container, so the same-boot stamp
    // shortcut below never applies and the strict path would read every sidecar.
    template<class DB, class Options>
    void open(const DB& db, const Options& opt, const File* conf_file=nullptr, bool trust_sidecars=false) {
        if(!file.open_map(opt.diag_load_index)||file.size<sizeof(hdr))
            throw std::runtime_error("cannot open diag index or truncated header");
        std::memcpy(&hdr,file.data,sizeof(hdr));
        if(!diag_index_known_magic(hdr.magic))
            throw std::runtime_error("invalid diag index magic (expected DIAGIDX1 or DIAGIDX2)");
        const bool is_weighted=weighted();
        const std::string name=format();
        const DiagIndexBinding bind=binding();
        if(bind==DIAG_BIND_INVALID)throw std::runtime_error("unsupported "+name+" version "+std::to_string(hdr.version));
        const bool coordinate=bind==DIAG_BIND_COORDINATE;
        const size_t header_bytes=sizeof(hdr)+(is_weighted?sizeof(conf):0);
        if(file.size<header_bytes)throw std::runtime_error("cannot open "+name+" or truncated header");
        if(hdr.header_bytes!=header_bytes||hdr.checksum!=diag_checksum(&hdr,offsetof(DiagIndexHeader,checksum)))
            throw std::runtime_error("invalid "+name+" header checksum or layout");
        if(is_weighted){
            std::memcpy(&conf,file.data+sizeof(hdr),sizeof(conf));
            if(conf.reserved||!conf.conf_words||
               conf.checksum!=diag_checksum(&conf,offsetof(DiagIndexConfidence,checksum)))
                throw std::runtime_error("invalid DIAGIDX2 confidence header checksum");
            if(!conf_file)
                throw std::runtime_error("DIAGIDX2 requires --conf-weight and a matching non-unit target .conf_u8"
                                         " applied to diag Stage-1");
        }else{
            conf=DiagIndexConfidence{};
            if(conf_file)
                throw std::runtime_error("DIAGIDX1 cannot be loaded with --conf-weight on a non-unit target .conf_u8. Build a DIAGIDX2 index.");
        }
        if(hdr.d!=uint32_t(opt.diag_d)||hdr.bits!=uint32_t(opt.diag_bits)||hdr.w!=uint32_t(opt.diag_w)||
           hdr.stride!=uint32_t(opt.diag_tstride)||hdr.seed!=opt.diag_seed||
           hdr.null_n!=uint32_t(opt.diag_null_n)||hdr.null_blocks!=DIAG_NULL_BLOCKS)
            throw std::runtime_error(name+" build flags mismatch (d, bits, w, tstride, seed or null selection)");
        if(is_weighted&&conf.conf_words!=uint32_t(diag_conf_words(hdr.w)))
            throw std::runtime_error("invalid DIAGIDX2 confidence window width");
        if(hdr.targets!=db.hdr->n_doms||hdr.alignable!=db.hdr->n_alignable||
           !hdr.null_targets||hdr.null_targets>hdr.alignable||hdr.windows>db.hdr->total_res||
           hdr.chunks>hdr.windows||!hdr.null_windows||hdr.null_windows>hdr.windows||
           hdr.windows>UINT64_MAX/(hdr.d+16))
            throw std::runtime_error("invalid "+name+" counts or target DB mismatch");
        auto expected=hdr;
        auto expected_conf=conf;
        diag_index_layout(expected,expected_conf);
        if(hdr.bytes!=file.size||expected.bytes!=hdr.bytes||
           std::memcmp(expected.offsets,hdr.offsets,sizeof(hdr.offsets))!=0||expected_conf.offset!=conf.offset)
            throw std::runtime_error("invalid "+name+" layout or truncated index");
        const auto base=diag_db_files(db,coordinate);
        std::array<const File*,5> files{base[0],base[1],base[2],base[3],is_weighted?conf_file:nullptr};
        const uint64_t boot=diag_boot_identity();
        for(size_t i=0;i<files.size();i++){
            const bool ext=i==4;
            if(ext&&!is_weighted)break;
            const auto& saved_stamp=ext?conf.db_stamp:hdr.db_stamp[i];
            const uint64_t saved_checksum=ext?conf.db_checksum:hdr.db_checksum[i];
            if(!files[i]){
                if(saved_checksum)throw std::runtime_error("missing sidecar bound by "+name);
                continue;
            }
            const auto stamp=diag_file_stamp(*files[i]);
            if(stamp.size!=saved_stamp.size)
                throw std::runtime_error(name+" target DB size mismatch for "+
                    (ext?std::string(".conf_u8"):"file "+std::to_string(i))+
                    " (expected "+std::to_string(saved_stamp.size)+" bytes, found "+std::to_string(stamp.size)+")");
            if(i!=0&&trust_sidecars)continue;
            // Same-boot file identity and ctime allow opening an unchanged,
            // previously fingerprinted DB without reading its large sidecars.
            if(i!=0&&boot&&boot==hdr.boot_identity&&std::memcmp(&stamp,&saved_stamp,sizeof(stamp))==0)continue;
            const auto* f=files[i];
            if(diag_checksum(f->data,f->size)!=saved_checksum)
                throw std::runtime_error(name+" target DB fingerprint mismatch "+
                                         (ext?"(.conf_u8)":"(contents or ID order)"));
            const auto after=diag_file_stamp(*f);
            if(std::memcmp(&stamp,&after,sizeof(stamp))!=0)
                throw std::runtime_error("target DB changed while checking "+name);
        }
        verified.assign((hdr.bytes-hdr.offsets[DI_CHECKSUMS])/sizeof(uint64_t),0);
        verify_range(hdr.offsets[DI_META],hdr.offsets[DI_CODES]-hdr.offsets[DI_META]);
        uint64_t window=0,chunk=0;
        uint64_t null_windows = 0;
        for(uint32_t i=0;i<hdr.targets;i++){
            auto entry=diag_index_target(db.doms[i],opt,window,chunk);
            if(std::memcmp(&entry,targets()+i,sizeof(entry))!=0)
                throw std::runtime_error("invalid "+name+" target group metadata");
            window+=entry.nwin;
            chunk+=(entry.nwin+15u)/16u;
        }
        if(window!=hdr.windows||chunk!=hdr.chunks)
            throw std::runtime_error("invalid "+name+" window or group counts");
        auto ids=diag_select_null_domains(db,opt);
        if(ids.size()!=hdr.null_targets||std::memcmp(ids.data(),section(DI_NULL_IDS),ids.size()*sizeof(uint32_t))!=0)
            throw std::runtime_error(name+" null selection mismatch (check --diag-null-n or --diag-null-list)");

        for (uint32_t id : ids) null_windows += targets()[id].nwin;
        if (null_windows != hdr.null_windows)
            throw std::runtime_error("invalid "+name+" null window count");
    }

    const uint32_t* null_ids() const {
        return reinterpret_cast<const uint32_t*>(section(DI_NULL_IDS));
    }
    const double* mean() const { return reinterpret_cast<const double*>(section(DI_MEAN)); }
    const double* covariance() const { return reinterpret_cast<const double*>(section(DI_COV)); }
};

struct AtomicFileDraft {
    int fd=-1;
    std::string temp,final;
    explicit AtomicFileDraft(const std::string& path):temp(path+".tmp.XXXXXX"),final(path){
        fd=::mkstemp(temp.data());
        if(fd<0)throw std::runtime_error("cannot create temporary file for "+path);
    }
    ~AtomicFileDraft(){
        if(fd>=0)::close(fd);
        if(!temp.empty())::unlink(temp.c_str());
    }
    void write(const void* data,uint64_t size,uint64_t offset) const {
        const auto* bytes=static_cast<const uint8_t*>(data);
        while(size){
            ssize_t n=::pwrite(fd,bytes,std::min<uint64_t>(size,DIAG_INDEX_BLOCK),(off_t)offset);
            if(n<0&&errno==EINTR)continue;
            if(n<=0)throw std::runtime_error("failed writing "+temp);
            size-=n;offset+=n;bytes+=n;
        }
    }
    void publish(){
        if(::fsync(fd)!=0||::rename(temp.c_str(),final.c_str())!=0)
            throw std::runtime_error("failed to sync or publish "+final);
        temp.clear();
        const size_t slash=final.rfind('/');
        const std::string parent=slash==std::string::npos?".":final.substr(0,slash+1);
        int dir=::open(parent.c_str(),O_RDONLY|O_DIRECTORY);
        if(dir<0)throw std::runtime_error("cannot open parent directory "+parent);
        const int rc=::fsync(dir);
        ::close(dir);
        if(rc!=0)throw std::runtime_error("cannot sync parent directory "+parent);
    }
};
