// aWarpSharp package 2016.06.23 for Avisynth+ and Avisynth 2.6
// based on Firesledge's 2015.12.30 for Avisynth 2.5
// aWarpSharp package 2012.03.28 for Avisynth 2.5
// Copyright (C) 2003 MarcFD, 2012 Skakov Pavel
// 2015 Firesledge
// 2016 pinterf
// This program is free software; you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation; either version 2 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.

#include "./avisynth.h"
#include "./ThreadPoolInterface.h"

#define AWARPSHARP_VERSION "aWarpSharpMT 2.3.0 JPSDR"

// AWX_H_BEGIN
namespace awx
{

enum Kind { KindWarpSharp2=0, KindWarpSharp, KindSobel, KindBlur, KindWarp, KindWarp4 };

// Chroma modes of aWarpSharp2/aSobel/aBlur/aWarp/aWarp4
enum Chroma
{
	ChromaZero=0,       // U/V are filled with the neutral value
	ChromaIgnore=1,     // "don't care": U/V are copied (aWarp4: point sampled from the 4x clip)
	ChromaCopy=2,       // U/V are copied
	ChromaProcess=3,    // U/V are processed with their own masks
	ChromaGuide=4,      // U/V are warped along the luma mask (warp filters only, sobel/blur do like 3)
	ChromaOnly=5,       // as 3, luma is not processed
	ChromaGuideOnly=6   // as 4, luma is not processed
};

struct Params
{
	Kind kind;
	int thresh,threshC;       // 0..255 (8 bits scale)
	int blur,blurV;           // passes
	int blurC,blurVC;
	int type;                 // 0: radius 6, 1: radius 2, MarcFD's blurs: 2 HQ, 3 fast 3-pass, 4 fast 1-pass
	int depth,depthV;         // -128..127
	int depthC,depthVC;
	int chroma;
	bool mpeg2;               // cplace="MPEG2"
	int mask;                 // edge mask: 0 SEt's (aWarpSharp2), 1 MarcFD's
	int wmode;                // warp: 0 aWarpSharp2's, 1 MarcFD's
	// aWarpSharp(original=true): aWarpSharp2 with mask=1, type=2..4, wmode=1 plus the two following
	bool original;
	int origDepth;            // warp depth in MarcFD's units: depth*blurlevel*128
	bool origShow;            // return the blurred mask in the luma plane
	bool sse41;               // the CPU has SSE4.1 (env->GetCPUFlags()): the SSE4.1 row kernels are used

	Params() : kind(KindWarpSharp2),thresh(128),threshC(128),blur(2),blurV(2),blurC(1),blurVC(1),type(0),
		depth(16),depthV(16),depthC(8),depthVC(8),chroma(4),mpeg2(false),mask(0),wmode(0),original(false),
		origDepth(0),origShow(false),sse41(false) {}
};

struct Format
{
	int width,height;     // luma size of the output (aWarp4: size of the edge mask clip)
	int bits;             // 8..16, 32 is float
	int planes;           // 1 (Y) or 3 (YUV)
	int ssw,ssh;          // chroma subsampling (log2)

	Format() : width(0),height(0),bits(8),planes(1),ssw(0),ssh(0) {}
	int PlaneWidth(int p) const { return (p!=0) ? (width >> ssw):width; }
	int PlaneHeight(int p) const { return (p!=0) ? (height >> ssh):height; }
};

struct FrameView
{
	const uint8_t *data[3];
	ptrdiff_t stride[3];    // bytes

	FrameView() { for (int i=0; i<3; i++) { data[i]=0; stride[i]=0; } }
};

struct FrameOut
{
	uint8_t *data[3];
	ptrdiff_t stride[3];    // bytes

	FrameOut() { for (int i=0; i<3; i++) { data[i]=0; stride[i]=0; } }
};

// ---- The stages run by the thread pool. Each one is a f_process of the pool: FP_BASE + stage*4 + sample type
// (0: 8 bits, 1: 9..16 bits, 2: float), executed by ExtRunStage() on a band [y0,y1) of the rows.
enum { FP_BASE=100 };
enum ExtStage
{
	StSobel=0,      // SEt's edge mask
	StSobelOrig,    // MarcFD's edge mask
	StBlurH,        // radius 6 / 2 blur, horizontal step (flag: 0 copies)
	StBlurV,        // vertical step
	StMarcH6,       // MarcFD's fast blur, 1 pass: horizontal
	StMarcV7,       // vertical
	StMarcH2,       // MarcFD's fast blur, 3 passes: horizontal
	StMarcV2,       // vertical
	StGuide,        // luma mask to chroma size
	StWarp,         // SEt's warp
	StMarcWarp,     // MarcFD's warp
	StCount
};

// Data of a stage. The planes are given by pointer and stride (in samples), w and h are the size of the destination.
struct ExtJob
{
	const void *src;
	ptrdiff_t src_stride;
	const void *edge;
	ptrdiff_t edge_stride;
	void *dst;
	ptrdiff_t dst_stride;
	int w,h;
	int bits;
	int thresh;               // 0..255 (8 bits scale)
	int type;                 // blur type
	int flag;
	int ssw,ssh,mpeg2;        // guide
	int smagl,depthH,depthV;  // warp
	int y0,y1;                // band of rows of this thread
	const void *kern;         // row kernels

	ExtJob() : src(0),src_stride(0),edge(0),edge_stride(0),dst(0),dst_stride(0),w(0),h(0),bits(8),thresh(0),type(0),
		flag(0),ssw(0),ssh(0),mpeg2(0),smagl(0),depthH(0),depthV(0),y0(0),y1(0),kern(0) {}
};

// Runs a stage of the engine over the rows [0,rows): the implementation splits it into bands for the threads of the
// pool (job.y0/y1 of each thread, f_process=fp) and returns when all are done.
class ExtDispatch
{
public:
	virtual ~ExtDispatch() {}
	virtual void Run(int fp,const ExtJob &job,int rows)=0;
};

// Body of the cases FP_BASE.. of the StaticThreadpool of the filters.
void ExtRunStage(int fp,const ExtJob &job);

class Engine
{
public:
	// Throws std::runtime_error (message for the user) on invalid parameters or formats.
	Engine(const Params &p,const Format &f);

	// src: the clip (aWarp4: 4 times the size of Format), edge: the mask clip of aWarp/aWarp4 (not used otherwise).
	// par can be 0, everything is done in the calling thread then.
	void Process(const FrameView &src,const FrameView &edge,const FrameOut &out,ExtDispatch *par) const;

private:
	template<typename T> void Run(const FrameView &src,const FrameView &edge,const FrameOut &out,ExtDispatch *par) const;

	Params p_;
	Format fmt_;
};

}
// AWX_H_END

typedef struct _MT_Data_Info_WarpSharp
{
	void *src_Y1,*src_Y2,*src_Y3;
	void *dst_Y1,*dst_Y2,*dst_Y3;
	int32_t src_pitch_Y1,src_pitch_Y2,src_pitch_Y3;
	int32_t dst_pitch_Y1,dst_pitch_Y2,dst_pitch_Y3;
	void *src_U1,*src_U2,*src_U3;
	void *dst_U1,*dst_U2,*dst_U3;
	int32_t src_pitch_U1,src_pitch_U2,src_pitch_U3;
	int32_t dst_pitch_U1,dst_pitch_U2,dst_pitch_U3;
	void *src_V1,*src_V2,*src_V3;
	void *dst_V1,*dst_V2,*dst_V3;
	int32_t src_pitch_V1,src_pitch_V2,src_pitch_V3;
	int32_t dst_pitch_V1,dst_pitch_V2,dst_pitch_V3;

	int32_t row_size_Y1,row_size_Y2,row_size_Y3;
	int32_t row_size_U1,row_size_U2,row_size_U3;
	int32_t row_size_V1,row_size_V2,row_size_V3;

	int32_t src_Y_h,src_U_h,src_V_h,dst_Y_h,dst_U_h,dst_V_h;
	int32_t tmp_Y_h,tmp_U_h,tmp_V_h;

	int32_t src_Y_h_min,src_Y_h_max,src_Y_w;
	int32_t src_UV_h_min,src_UV_h_max,src_UV_w;
	int32_t dst_Y_h_min,dst_Y_h_max,dst_Y_w;
	int32_t dst_UV_h_min,dst_UV_h_max,dst_UV_w;
	bool top,bottom;

	bool processH,processV,cprocessH,cprocessV;
	int SubW_U,SubH_U;

	// Used by the stages of the new functions (f_process FP_BASE..)
	awx::ExtJob ext;

} MT_Data_Info_WarpSharp;


class aWarpSharp : public GenericVideoFilter
{
public:
	aWarpSharp(PClip _child, int _thresh, int _blur_level, int _blur_type, int _depth, int _chroma, int _depthC, 
		bool _cplace_mpeg2_flag, int _blur_levelV, int _depthV, int _depthVC, int _blur_levelC, int _blur_levelVC,
		int _threshC,bool _original, int _original_depth, bool _original_show,
		int _mask,int _wmode,
		uint8_t _threads,bool _sleep, bool negativePrefetch, bool _avsp, IScriptEnvironment *env);
	virtual ~aWarpSharp();

	PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment *env);
	int __stdcall SetCacheHints(int cachehints, int frame_range);

private:
	int thresh,threshC;
	int blur_level,blur_levelV;
	int blur_levelC,blur_levelVC;
	int depth,depthV;
	int depthC,depthVC;
	int chroma;
	int blur_type;
	bool cplace_mpeg2_flag;
	bool original,original_show;
	int original_depth;

	bool grey,avsp,isRGBPfamily,isAlphaChannel,has_at_least_v8;
	uint8_t pixelsize; // AVS16
	uint8_t bits_per_pixel;


	// aWarpSharp_ext engine (32 bits float, mask, wmode, type 2..4, original)
	int mask,wmode;
	bool use_ext;
	awx::Engine *ext_engine;
	PVideoFrame GetFrame_Ext(int n, IScriptEnvironment *env);

	Public_MT_Data_Thread MT_Thread[MAX_MT_THREADS];
	MT_Data_Info_WarpSharp MT_Data[MAX_MT_THREADS];
	uint8_t threads,threads_number;
	bool sleep;
	uint32_t UserId;
	
	ThreadPoolFunction StaticThreadpoolF;

	static void StaticThreadpool(void *ptr);
};


class aSobel : public GenericVideoFilter
{
public:
  aSobel(PClip _child, int _thresh, int _chroma, int _threshC,int _mask,uint8_t _threads,bool _sleep, bool negativePrefetch,
	  bool _avsp, IScriptEnvironment *env);
  virtual ~aSobel();

  PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment *env);
  int __stdcall SetCacheHints(int cachehints, int frame_range);

private:
  int thresh,threshC;
  int chroma;

  bool grey,avsp,isRGBPfamily,isAlphaChannel,has_at_least_v8;
  uint8_t pixelsize; // AVS16
  uint8_t bits_per_pixel;


	// aWarpSharp_ext engine (32 bits float, mask, wmode, type 2..4, original)
	int mask,wmode;
	bool use_ext;
	awx::Engine *ext_engine;
	PVideoFrame GetFrame_Ext(int n, IScriptEnvironment *env);

	Public_MT_Data_Thread MT_Thread[MAX_MT_THREADS];
	MT_Data_Info_WarpSharp MT_Data[MAX_MT_THREADS];
	uint8_t threads,threads_number;
	bool sleep;
	uint32_t UserId;
	
	ThreadPoolFunction StaticThreadpoolF;

	static void StaticThreadpool(void *ptr);
};


class aBlur : public GenericVideoFilter
{
public:
  aBlur(PClip _child, int _blur_level, int _blur_type, int _chroma, int _blur_levelV,
	   int _blur_levelC, int _blur_levelVC,uint8_t _threads,bool _sleep, bool negativePrefetch,
	   bool _avsp,IScriptEnvironment *env);
  virtual ~aBlur();

  PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment *env);
  int __stdcall SetCacheHints(int cachehints, int frame_range);

private:
  int blur_level,blur_levelV;
   int blur_levelC,blur_levelVC;
  int blur_type;
  int chroma;

  bool grey,avsp,isRGBPfamily,isAlphaChannel,has_at_least_v8;
  uint8_t pixelsize; // AVS16
  uint8_t bits_per_pixel;


	// aWarpSharp_ext engine (32 bits float, mask, wmode, type 2..4, original)
	int mask,wmode;
	bool use_ext;
	awx::Engine *ext_engine;
	PVideoFrame GetFrame_Ext(int n, IScriptEnvironment *env);

	Public_MT_Data_Thread MT_Thread[MAX_MT_THREADS];
	MT_Data_Info_WarpSharp MT_Data[MAX_MT_THREADS];
	uint8_t threads,threads_number;
	bool sleep;
	uint32_t UserId;
	
	ThreadPoolFunction StaticThreadpoolF;

	static void StaticThreadpool(void *ptr);
};


class aWarp : public GenericVideoFilter
{
public:
  aWarp(PClip _child, PClip _edges, int _depth, int _chroma, int _depthC, bool _cplace_mpeg2_flag,
	  int _depthV, int _depthVC,int _wmode,uint8_t _threads,bool _sleep, bool negativePrefetch,
	  bool _avsp, IScriptEnvironment *env);
  virtual ~aWarp();

  PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment *env);
  int __stdcall SetCacheHints(int cachehints, int frame_range);

private:
  PClip edges;
  int depth,depthV;
  int depthC,depthVC;
  int chroma;
  bool cplace_mpeg2_flag;

  bool grey,avsp,isRGBPfamily,isAlphaChannel,has_at_least_v8;
  uint8_t pixelsize; // AVS16
  uint8_t bits_per_pixel;


	// aWarpSharp_ext engine (32 bits float, mask, wmode, type 2..4, original)
	int mask,wmode;
	bool use_ext;
	awx::Engine *ext_engine;
	PVideoFrame GetFrame_Ext(int n, IScriptEnvironment *env);

	Public_MT_Data_Thread MT_Thread[MAX_MT_THREADS];
	MT_Data_Info_WarpSharp MT_Data[MAX_MT_THREADS];
	uint8_t threads,threads_number;
	bool sleep;
	uint32_t UserId;
	
	ThreadPoolFunction StaticThreadpoolF;

	static void StaticThreadpool(void *ptr);
};


class aWarp4 : public GenericVideoFilter
{
public:
  aWarp4(PClip _child, PClip _edges, int _depth, int _chroma, int _depthC, bool _cplace_mpeg2_flag,
	  int _depthV, int _depthVC,uint8_t _threads,bool _sleep, bool negativePrefetch,
	  bool _avsp, IScriptEnvironment *env);
  virtual ~aWarp4();

  PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment *env);
  int __stdcall SetCacheHints(int cachehints, int frame_range);

private:
  PClip edges;
  int depth,depthV;
  int depthC,depthVC;
  int chroma;
  bool cplace_mpeg2_flag;

  bool grey,avsp,isRGBPfamily,isAlphaChannel,has_at_least_v8;
  uint8_t pixelsize; // AVS16
  uint8_t bits_per_pixel;


	// aWarpSharp_ext engine (32 bits float, mask, wmode, type 2..4, original)
	int mask,wmode;
	bool use_ext;
	awx::Engine *ext_engine;
	PVideoFrame GetFrame_Ext(int n, IScriptEnvironment *env);

	Public_MT_Data_Thread MT_Thread[MAX_MT_THREADS];
	MT_Data_Info_WarpSharp MT_Data[MAX_MT_THREADS];
	uint8_t threads,threads_number;
	bool sleep;
	uint32_t UserId;
	
	ThreadPoolFunction StaticThreadpoolF;

	static void StaticThreadpool(void *ptr);
};