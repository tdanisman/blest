#!/bin/sh
# Make an MSVC-compilable copy of PDX (sigmod branch) headers. Only portability changes:
#  - variable-length arrays `float query[pdx_data.num_dimensions]` -> fixed buffer of PDX_PORT_MAX_D floats
#  - POSIX-only includes (sys/mman.h, unistd.h, ...) removed from utils/file_reader.hpp and utils/tictoc.hpp;
#    file reading uses std::ifstream only (the original also reads with ifstream after fstat).
# The search algorithms are untouched.
set -e
SRC="$(dirname "$0")/../third_party/PDX_sigmod"
DST="$(dirname "$0")/../third_party/PDX_sigmod_msvc"
mkdir -p "$DST/include"; rm -rf "$DST"/include/* "$DST"/LICENSE
cp -r "$SRC/include/." "$DST/include/"; cp "$SRC"/LICENSE* "$DST/" 2>/dev/null || echo "MIT License, see https://github.com/cwida/PDX" > "$DST/LICENSE"
cd "$DST/include"
sed -i 's/alignas(64) float query\[pdx_data.num_dimensions\];/alignas(64) float query[PDX_PORT_MAX_D];/; s/^\(\s*\)float query\[pdx_data.num_dimensions\];/\1alignas(64) float query[PDX_PORT_MAX_D];/' pdx/pdxearch.hpp
sed -i 's/^#define EMBEDDINGSEARCH_PDXEARCH_HPP/#define EMBEDDINGSEARCH_PDXEARCH_HPP\n#ifndef PDX_PORT_MAX_D\n#define PDX_PORT_MAX_D 1024\n#endif\n#ifndef PDX_PORT_MAX_GROUP\n#define PDX_PORT_MAX_GROUP 65536\n#endif/' pdx/pdxearch.hpp
# thread safety for parallel queries without changing the generated code: the searcher keeps its
# static scratch arrays, but the class gets an extra template parameter SLOT, so each thread uses
# its own instantiation (and therefore its own static arrays). Their fixed size 10240 (overflowed
# by IVF lists > 10240) becomes PDX_PORT_MAX_GROUP (16384, above every group/list size we use).
sed -i 's/\[10240\]/[PDX_PORT_MAX_GROUP]/' pdx/pdxearch.hpp
sed -i 's/#define PDX_PORT_MAX_GROUP 65536/#define PDX_PORT_MAX_GROUP 16384/' pdx/pdxearch.hpp
sed -i 's/^template<DistanceFunction ALPHA=L2>$/template<DistanceFunction ALPHA=L2, int SLOT=0>/' pdx/pdxearch.hpp
sed -i 's/^class PDXBondSearcher : public PDXearch<L2> {/template<int SLOT=0>\nclass PDXBondSearcher : public PDXearch<L2, SLOT> {/; s/^\(\s*\)PDXearch(pdx_index,/\1PDXearch<L2, SLOT>(pdx_index,/; s/memcpy((void \*) query, (void \*) raw_query, pdx_data.num_dimensions/memcpy((void *) query, (void *) raw_query, this->pdx_data.num_dimensions/' pdx/bond.hpp
for f in utils/file_reader.hpp utils/tictoc.hpp; do
  sed -i '/#include <sys\/mman.h>/d; /#include <sys\/types.h>/d; /#include <unistd.h>/d; /#include <fcntl.h>/d; /#include <linux\/mman.h>/d' $f
done
# file_reader: replace open/fstat size query by ifstream seek
python - <<'PY'
p='utils/file_reader.hpp'; s=open(p).read()
old_a='''    size_t file_size;
    struct stat file_stats;
    
    int fd = ::open(filename.c_str(), O_RDONLY);
    fstat(fd, &file_stats);
    file_size = file_stats.st_size;'''
old_b='''    size_t file_size;
    struct stat file_stats;

    int fd = ::open(filename.c_str(), O_RDONLY);
    fstat(fd, &file_stats);
    file_size = file_stats.st_size;'''
new='''    size_t file_size;
    { std::ifstream sz(filename.c_str(), std::ios::binary | std::ios::ate); file_size = (size_t)sz.tellg(); }'''
assert old_a in s and old_b in s
s=s.replace(old_a,new).replace(old_b,new).replace('#include <sys/stat.h>\n','')
open(p,'w').write(s)
PY
grep -n "PDX_PORT_MAX_D" pdx/pdxearch.hpp
