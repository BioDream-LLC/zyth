// A driver for Morten Mikkelsen's reference mikktspace.c (zlib licence, fetched by tests/ref/mikk_ref.py,
// not kept here): it reads a mesh and writes the tangent MikkTSpace gives every corner.
// Input: n_verts n_idx, then positions (3 floats), normals, uvs (2), indices (u32); writes the
// tangent of every corner (4 floats: xyz, sign), in face order
#include <stdio.h>
#include <stdlib.h>
#include "mikktspace.h"
typedef struct { unsigned nv, ni; float *p, *n, *uv; unsigned *ix; float *out; } M;
static int nf(const SMikkTSpaceContext *c) { return ((M*)c->m_pUserData)->ni / 3; }
static int nvf(const SMikkTSpaceContext *c, int f) { return 3; }
static void pos(const SMikkTSpaceContext *c, float o[], int f, int v) { M *m = c->m_pUserData; unsigned i = m->ix[f*3+v]; o[0]=m->p[i*3]; o[1]=m->p[i*3+1]; o[2]=m->p[i*3+2]; }
static void nor(const SMikkTSpaceContext *c, float o[], int f, int v) { M *m = c->m_pUserData; unsigned i = m->ix[f*3+v]; o[0]=m->n[i*3]; o[1]=m->n[i*3+1]; o[2]=m->n[i*3+2]; }
static void tex(const SMikkTSpaceContext *c, float o[], int f, int v) { M *m = c->m_pUserData; unsigned i = m->ix[f*3+v]; o[0]=m->uv[i*2]; o[1]=m->uv[i*2+1]; }
static void set(const SMikkTSpaceContext *c, const float t[], float s, int f, int v) { M *m = c->m_pUserData; float *o = m->out + (f*3+v)*4; o[0]=t[0]; o[1]=t[1]; o[2]=t[2]; o[3]=s; }
int main(int argc, char **argv) {
  FILE *in = fopen(argv[1], "rb"); M m;
  fread(&m.nv, 4, 1, in); fread(&m.ni, 4, 1, in);
  m.p = malloc(m.nv*12); m.n = malloc(m.nv*12); m.uv = malloc(m.nv*8); m.ix = malloc(m.ni*4); m.out = malloc(m.ni*16);
  fread(m.p, 12, m.nv, in); fread(m.n, 12, m.nv, in); fread(m.uv, 8, m.nv, in); fread(m.ix, 4, m.ni, in); fclose(in);
  SMikkTSpaceInterface it = { nf, nvf, pos, nor, tex, set, NULL };
  SMikkTSpaceContext ctx = { &it, &m };
  if (!genTangSpaceDefault(&ctx)) return 1;
  FILE *out = fopen(argv[2], "wb"); fwrite(m.out, 16, m.ni, out); fclose(out);
  return 0;
}
