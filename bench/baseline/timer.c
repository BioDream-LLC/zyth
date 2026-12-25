// timer N [VAR=VAL::]"prog args" ...: starts each program in turn N times (posix_spawn, stdout to
// /dev/null, no shell), prints the best and the median wall-clock microseconds of each
#define _GNU_SOURCE
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <fcntl.h>
#include <sys/wait.h>
extern char **environ;
static int cmp(const void*a,const void*b){double x=*(double*)a,y=*(double*)b;return x<y?-1:x>y;}
int main(int c,char**v){int n=atoi(v[1]);int m=c-2;double*t=malloc(sizeof(double)*n*m);
 char*path[64];char**env[64];
 int ne=0;while(environ[ne])ne++;
 for(int j=0;j<m;j++){char*s=strdup(v[j+2]);char*p=strstr(s,"::");env[j]=malloc(sizeof(char*)*(ne+2));memcpy(env[j],environ,sizeof(char*)*ne);
  if(p){*p=0;env[j][ne]=s;env[j][ne+1]=0;path[j]=p+2;}else{env[j][ne]=0;path[j]=s;}}
 posix_spawn_file_actions_t fa;posix_spawn_file_actions_init(&fa);
 posix_spawn_file_actions_addopen(&fa,1,"/dev/null",O_WRONLY,0);
 for(int i=0;i<n;i++)for(int j=0;j<m;j++){struct timespec a,b;pid_t p;char*av[64];int ac=0;{static char cp[64][4096];strcpy(cp[j],path[j]);char*t=strtok(cp[j]," ");while(t&&ac<63){av[ac++]=t;t=strtok(0," ");}av[ac]=0;}
  clock_gettime(CLOCK_MONOTONIC,&a);
  if(posix_spawn(&p,av[0],&fa,0,av,env[j])){perror("spawn");return 1;}
  int st;waitpid(p,&st,0);clock_gettime(CLOCK_MONOTONIC,&b);
  if(!WIFEXITED(st)||WEXITSTATUS(st)){fprintf(stderr,"%s failed\n",path[j]);return 1;}
  t[j*n+i]=(b.tv_sec-a.tv_sec)*1e6+(b.tv_nsec-a.tv_nsec)/1e3;}
 for(int j=0;j<m;j++){qsort(t+j*n,n,sizeof(double),cmp);printf("%9.0f %9.0f  %s\n",t[j*n],t[j*n+n/2],v[j+2]);}
 return 0;}
