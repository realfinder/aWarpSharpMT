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

#include <emmintrin.h>
#include <smmintrin.h>
#include <immintrin.h> // _mm_undefined

#include "./avs/minmax.h"
#include <stdexcept>
#include <stddef.h>
#include <stdint.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>
#include "./aWarpSharp.h"

// For VS2010
#ifndef _mm_undefined_si128
#define _mm_undefined_si128 _mm_setzero_si128
#endif

#define myfree(ptr) if (ptr!=nullptr) { free(ptr); ptr=nullptr;}
#define myAlignedFree(ptr) if (ptr!=nullptr) { _aligned_free(ptr); ptr=nullptr;}

static bool aWarpSharp_Enable_SSE2,aWarpSharp_Enable_SSE41,aWarpSharp_Enable_AVX;

static ThreadPoolInterface *poolInterface;

extern "C" void JPSDR_Warp2_8_SSE2(const unsigned char *psrc,const unsigned char *pedg,unsigned char *pdst,int32_t src_pitch,
	int32_t edg_pitchp,int32_t edg_pitchn,int32_t y_limit_min,int32_t y_limit_max,const short *x_limit_min,const short *x_limit_max,
	int32_t i_,int32_t depthH,int32_t depthV);
extern "C" void JPSDR_Warp2_8_AVX(const unsigned char *psrc,const unsigned char *pedg,unsigned char *pdst,int32_t src_pitch,
	int32_t edg_pitchp,int32_t edg_pitchn,int32_t y_limit_min,int32_t y_limit_max,const short *x_limit_min,const short *x_limit_max,
	int32_t i_,int32_t depthH,int32_t depthV);
extern "C" void JPSDR_Warp0_8_SSE2(const unsigned char *psrc,const unsigned char *pedg,unsigned char *pdst,int32_t src_pitch,
	int32_t edg_pitchp,int32_t edg_pitchn,int32_t y_limit_min,int32_t y_limit_max,const short *x_limit_min,const short *x_limit_max,
	int32_t i_,uint32_t depthH,int32_t depthV);
extern "C" void JPSDR_Warp0_8_AVX(const unsigned char *psrc,const unsigned char *pedg,unsigned char *pdst,int32_t src_pitch,
	int32_t edg_pitchp,int32_t edg_pitchn,int32_t y_limit_min,int32_t y_limit_max,const short *x_limit_min,const short *x_limit_max,
	int32_t i_,int32_t depthH,int32_t depthV);

extern "C" void JPSDR_Sobel_8_SSE2(const unsigned char *psrc,unsigned char *pdst,int32_t src_pitch,int32_t y_,int32_t height,
	int32_t i_,int32_t thresh);
extern "C" void JPSDR_Sobel_8_SSE2_a(const unsigned char *psrc,unsigned char *pdst,int32_t src_pitch,int32_t y_,int32_t height,
	int32_t i_,int32_t thresh);
extern "C" void JPSDR_Sobel_8_SSE2_b(const unsigned char *psrc,unsigned char *pdst,int32_t src_pitch,int32_t y_,int32_t height,
	int32_t i_,int32_t thresh);
extern "C" void JPSDR_Sobel_8_AVX(const unsigned char *psrc,unsigned char *pdst,int32_t src_pitch,int32_t y_,int32_t height,
	int32_t i_,int32_t thresh);
extern "C" void JPSDR_Sobel_8_AVX_a(const unsigned char *psrc,unsigned char *pdst,int32_t src_pitch,int32_t y_,int32_t height,
	int32_t i_,int32_t thresh);
extern "C" void JPSDR_Sobel_8_AVX_b(const unsigned char *psrc,unsigned char *pdst,int32_t src_pitch,int32_t y_,int32_t height,
	int32_t i_,int32_t thresh);
extern "C" void JPSDR_Sobel_16_SSE2(const unsigned char *psrc,unsigned char *pdst,int32_t src_pitch,int32_t y_,int32_t height,
	int32_t i_,int32_t thresh);
extern "C" void JPSDR_Sobel_16_SSE2_a(const unsigned char *psrc,unsigned char *pdst,int32_t src_pitch,int32_t y_,int32_t height,
	int32_t i_,int32_t thresh);
extern "C" void JPSDR_Sobel_16_SSE2_b(const unsigned char *psrc,unsigned char *pdst,int32_t src_pitch,int32_t y_,int32_t height,
	int32_t i_,int32_t thresh);
extern "C" void JPSDR_Sobel_16_AVX(const unsigned char *psrc,unsigned char *pdst,int32_t src_pitch,int32_t y_,int32_t height,
	int32_t i_,int32_t thresh);
extern "C" void JPSDR_Sobel_16_AVX_a(const unsigned char *psrc,unsigned char *pdst,int32_t src_pitch,int32_t y_,int32_t height,
	int32_t i_,int32_t thresh);
extern "C" void JPSDR_Sobel_16_AVX_b(const unsigned char *psrc,unsigned char *pdst,int32_t src_pitch,int32_t y_,int32_t height,
	int32_t i_,int32_t thresh);

extern "C" void JPSDR_H_BlurR6_8_SSE2(unsigned char *psrc2,unsigned char *ptmp2,int32_t src_row_size_16);
extern "C" void JPSDR_H_BlurR6_8_AVX(unsigned char *psrc2,unsigned char *ptmp2,int32_t src_row_size,const unsigned char *dq0toF);

extern "C" void JPSDR_H_BlurR6a_8_SSE2(unsigned char *psrc2,unsigned char *ptmp2);
extern "C" void JPSDR_H_BlurR6b_8_SSE2(unsigned char *psrc2,unsigned char *ptmp2);
extern "C" void JPSDR_H_BlurR6c_8_SSE2(unsigned char *psrc2,unsigned char *ptmp2);

extern "C" void JPSDR_V_BlurR6a_8_SSE2(unsigned char *psrc2,unsigned char *ptmp2,int32_t tmp_pitch, int32_t src_row_size_16);
extern "C" void JPSDR_V_BlurR6b_8_SSE2(unsigned char *psrc2,unsigned char *ptmp2,int32_t tmp_pitch, int32_t src_row_size_16);
extern "C" void JPSDR_V_BlurR6c_8_SSE2(unsigned char *psrc2,unsigned char *ptmp2,int32_t tmp_pitch, int32_t src_row_size_16);

extern "C" void JPSDR_V_BlurR6a_8_AVX(unsigned char *psrc2,unsigned char *ptmp2,int32_t tmp_pitch, int32_t src_row_size_16);
extern "C" void JPSDR_V_BlurR6b_8_AVX(unsigned char *psrc2,unsigned char *ptmp2,int32_t tmp_pitch, int32_t src_row_size_16);
extern "C" void JPSDR_V_BlurR6c_8_AVX(unsigned char *psrc2,unsigned char *ptmp2,int32_t tmp_pitch, int32_t src_row_size_16);

extern "C" void JPSDR_H_BlurR6_16_SSE2(unsigned char *psrc2,unsigned char *ptmp2,int32_t src_row_size_16);
extern "C" void JPSDR_H_BlurR6a_16_SSE2(unsigned char *psrc2,unsigned char *ptmp2);
extern "C" void JPSDR_H_BlurR6b_16_SSE2(unsigned char *psrc2,unsigned char *ptmp2);
extern "C" void JPSDR_H_BlurR6c_16_SSE2(unsigned char *psrc2,unsigned char *ptmp2);

extern "C" void JPSDR_H_BlurR6_16_AVX(unsigned char *psrc2,unsigned char *ptmp2,int32_t src_row_size_16);
extern "C" void JPSDR_H_BlurR6a_16_AVX(unsigned char *psrc2,unsigned char *ptmp2);
extern "C" void JPSDR_H_BlurR6b_16_AVX(unsigned char *psrc2,unsigned char *ptmp2);
extern "C" void JPSDR_H_BlurR6c_16_AVX(unsigned char *psrc2,unsigned char *ptmp2);

extern "C" void JPSDR_V_BlurR6a_16_SSE2(unsigned char *psrc2,unsigned char *ptmp2,int32_t tmp_pitch, int32_t src_row_size_16);
extern "C" void JPSDR_V_BlurR6b_16_SSE2(unsigned char *psrc2,unsigned char *ptmp2,int32_t tmp_pitch, int32_t src_row_size_16);
extern "C" void JPSDR_V_BlurR6c_16_SSE2(unsigned char *psrc2,unsigned char *ptmp2,int32_t tmp_pitch, int32_t src_row_size_16);

extern "C" void JPSDR_V_BlurR6a_16_AVX(unsigned char *psrc2,unsigned char *ptmp2,int32_t tmp_pitch, int32_t src_row_size_16);
extern "C" void JPSDR_V_BlurR6b_16_AVX(unsigned char *psrc2,unsigned char *ptmp2,int32_t tmp_pitch, int32_t src_row_size_16);
extern "C" void JPSDR_V_BlurR6c_16_AVX(unsigned char *psrc2,unsigned char *ptmp2,int32_t tmp_pitch, int32_t src_row_size_16);

extern "C" void JPSDR_H_BlurR2_8_SSE2(unsigned char *psrc2,unsigned char *ptmp2,int32_t src_row_size_16);
extern "C" void JPSDR_H_BlurR2_8_AVX(unsigned char *psrc2,unsigned char *ptmp2,int32_t src_row_size,const unsigned char *dq0toF);

extern "C" void JPSDR_H_BlurR2a_8_SSE2(unsigned char *psrc2,unsigned char *ptmp2);

extern "C" void JPSDR_V_BlurR2_8_SSE2(unsigned char *psrc2,unsigned char *ptmp2,int32_t src_row_size_16,
	int32_t tmp_pitchp1,int32_t tmp_pitchp2,int32_t tmp_pitchn1,int32_t tmp_pitchn2);
extern "C" void JPSDR_V_BlurR2_8_AVX(unsigned char *psrc2,unsigned char *ptmp2,int32_t src_row_size_16,
	int32_t tmp_pitchp1,int32_t tmp_pitchp2,int32_t tmp_pitchn1,int32_t tmp_pitchn2);

extern "C" void JPSDR_H_BlurR2_16_SSE2(unsigned char *psrc2,unsigned char *ptmp2,int32_t src_row_size_16);
extern "C" void JPSDR_H_BlurR2a_16_SSE2(unsigned char *psrc2,unsigned char *ptmp2);

extern "C" void JPSDR_H_BlurR2_16_AVX(unsigned char *psrc2,unsigned char *ptmp2,int32_t src_row_size_16);
extern "C" void JPSDR_H_BlurR2a_16_AVX(unsigned char *psrc2,unsigned char *ptmp2);

extern "C" void JPSDR_V_BlurR2_16_SSE2(unsigned char *psrc2,unsigned char *ptmp2,int32_t src_row_size_16,
	int32_t tmp_pitchp1,int32_t tmp_pitchp2,int32_t tmp_pitchn1,int32_t tmp_pitchn2);
extern "C" void JPSDR_V_BlurR2_16_AVX(unsigned char *psrc2,unsigned char *ptmp2,int32_t src_row_size_16,
	int32_t tmp_pitchp1,int32_t tmp_pitchp2,int32_t tmp_pitchn1,int32_t tmp_pitchn2);

extern "C" void JPSDR_GuideChroma1_8_SSE2(const unsigned char *py,unsigned char *pu,int32_t pitch_y,int32_t width_uv_8);
extern "C" void JPSDR_GuideChroma2_8_SSE2(const unsigned char *py,unsigned char *pu,int32_t width_uv_8);
extern "C" void JPSDR_GuideChroma1_8_AVX(const unsigned char *py,unsigned char *pu,int32_t pitch_y,int32_t width_uv_8);
extern "C" void JPSDR_GuideChroma2_8_AVX(const unsigned char *py,unsigned char *pu,int32_t width_uv_8);

extern "C" void JPSDR_GuideChroma1_16_AVX(const uint16_t *py,uint16_t *pu,int32_t pitch_y,int32_t width_uv_8);
extern "C" void JPSDR_GuideChroma2_16_AVX(const uint16_t *py,uint16_t *pu,int32_t width_uv_8);

__declspec(align(16)) static const unsigned char dq0toF[0x10]={0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};


static AVS_FORCEINLINE int32_t avg(int32_t a, int32_t b) { return((a+b+1)/2); }


// warp0: SMAGL is 0
// warp2: SMAGL is 2 called from aWarp4
// uint8_t or uint16_t
template<int SMAGL,typename pixel_t>
static void warp_c(const unsigned char *srcp8,const unsigned char *edgep8,unsigned char *dstp8,const int32_t src_pitch_,
  const int32_t edge_pitch_,const int32_t dst_pitch_,const int32_t width,const int32_t height,int depth,int depthV,
  const uint8_t bits_per_sample)
{
  const pixel_t *srcp = (const pixel_t *)srcp8;
  const pixel_t *srcp2 = (const pixel_t *) (srcp8+(((height==1) && (SMAGL==0)) ? 0:src_pitch_));
  const pixel_t *edgeptr = (const pixel_t *)edgep8;
  pixel_t *dstp = (pixel_t *)dstp8;

  const int32_t src_pitch = src_pitch_/sizeof(pixel_t);
  const int32_t edge_pitch = edge_pitch_/sizeof(pixel_t);
  const int32_t dst_pitch = dst_pitch_/sizeof(pixel_t);

  const int SMAG = 1 << SMAGL; // 180313

  const int wmod8 = ((int)width >> 3) << 3;
  const int lastx = ((width&7)!=0) ? wmod8 : ((wmod8>8) ? wmod8-8:0);
  const int beforelastx = (lastx>8) ? lastx-8:0;

  const int32_t c = width-1;
  const bool width_m8 = (width>8);
  const int width_m16 = (width>16) ? ((int)width)-16:0;
  const int width_left8 = (int)width-lastx;

  const int32_t x_limit_min[8] = {0*SMAG,-1*SMAG,-2*SMAG,-3*SMAG,-4*SMAG,-5*SMAG,-6*SMAG,-7*SMAG};
  const int32_t x_limit_max[8] = {c*SMAG,(c-1)*SMAG,(c-2)*SMAG,(c-3)*SMAG,(c-4)*SMAG,(c-5)*SMAG,(c-6)*SMAG,(c-7)*SMAG};

  const int32_t pixel_max = (1 << bits_per_sample)-1;

  const int ARITH_BITS = 7;
  const int ARITH_ONE = (1 << ARITH_BITS); // 128
  const int ARITH_ROUNDER = (1 << (ARITH_BITS - 1)); // 64

  // depth is 8 bits, scale up to always have 30 bit result
  // bits_per_sample  diff of two uint_16   depth bitdepth   result bitdepth
  //                                        mul'd depth bd   max safe result bd
  //        16               17                    8            17+8=25
  //                                               13           17+13=30
  //        14               15                    8            15+8=23
  //                                               15           15+15=30
  //        12               13                    8            13+8=21
  //                                               17           13+17=30
  //        10               11                    8            11+8=19
  //                                               19           11+19=30
  //         8                9                    8             9+8=17  (like at 8 bit pixels, but there we shift the pixels by 7 instead of depthV )
  //                    diff shl7: 16 bits         8            16+8=24

  // good for 8 bit
  depth <<= (21-bits_per_sample);
  depthV <<= (21-bits_per_sample);

  for (int32_t y=0; y<height; y++)
  {
    const int32_t y_limit_min = -y*ARITH_ONE;
    const int32_t y_limit_max = (height-1-y)*ARITH_ONE -1;
    const int32_t edg_pitchp = (y!=0) ? -edge_pitch:0;
    const int32_t edg_pitchn = (y!=(height-1)) ? edge_pitch:0;

    const pixel_t *edgprev_ptr=edgeptr,*edgnext_ptr=edgeptr;
    pixel_t *dst=dstp;

    edgprev_ptr += edg_pitchp;
    edgnext_ptr += edg_pitchn;

    int32_t edge_right[8],edge_left[8];
	
	if (width_m8)
	{
		for (uint8_t i=1; i<8; i++)
		{
			edge_left[i]=edgeptr[i-1];
			edge_right[i]=edgeptr[i+1];
		}
		edge_left[0]=edge_left[1];
		edge_right[0]=edgeptr[1];
	}
	else
	{
		if (width>2)
		{
			for (uint8_t i=1; i<(width-1); i++)
			{
				edge_left[i]=edgeptr[i-1];
				edge_right[i]=edgeptr[i+1];
			}
			edge_left[0]=edge_left[1];
			edge_right[0]=edgeptr[1];
			edge_left[width-1]=edgeptr[width-2];
			edge_right[width-1]=edgeptr[width-1];
		}
		else
		{
			if (width==2)
			{
				edge_left[0]=edgeptr[0];
				edge_right[0]=edgeptr[1];
				edge_left[1]=edgeptr[0];
				edge_right[1]=edgeptr[1];
			}
			else
			{
				edge_left[0]=edgeptr[0];
				edge_right[0]=edgeptr[0];
			}
		}
	}

    int32_t vert[8], horiz[8];
    int32_t horiz_weight[8];
    int32_t vert_weight[8];
    int32_t horiz_offset_x1[8];
    int32_t curr_0[8],curr_1[8];
    int32_t bottom_0[8],bottom_1[8];
    int32_t curr[8],bottom[8];
    int32_t result[8];
    bool b0[8],b3[8];

	for (int x=0; x<width_m16; x+=8)
    {
      for (uint8_t i=0; i<8; i++)
      {
        // depth is -128..127, src is scaled up to give mul result of 30 bits
        // we are shifting it back by 12 to get a 7-bit fractional integer arithmetic
        horiz[i]=((edge_left[i]-edge_right[i])*depth) >> 14; // depth scaled left-right
        vert[i]=((edgprev_ptr[x+i]-edgnext_ptr[x+i])*depthV) >> 14; // depthV scaled top-bottom
      }
      // guard vertical offsets
      for (uint8_t i=0; i<8; i++)
        vert[i]=max(min(vert[i],y_limit_max),y_limit_min);

      for (uint8_t i=0; i<8; i++)
      {
        // remainder of the division by 128 (or 32 if it was shifted left by 2 above)
        horiz_weight[i]=(horiz[i] << SMAGL) & 0x7F; // fractional part: for fine weighting
        vert_weight[i]=(vert[i]  << SMAGL) & 0x7F;
        horiz[i] >>= (7-SMAGL); // integer part: the offset itself
        vert[i] >>= (7-SMAGL); // shift by 7 (or 5); division by 128 (or 32)
      }

      // horizontal things
      for (uint8_t i=0; i<8; i++)
        horiz[i] += x << SMAGL;

      // guard horizontal offsets min/max
      for (uint8_t i=0; i<8; i++)
        horiz_offset_x1[i]=max(min(x_limit_max[i],horiz[i]),x_limit_min[i]);

      // mask out out-of-screen offset weights
      for (uint8_t i=0; i<8; i++)
      {
        b3[i] = x_limit_max[i]>(horiz[i]);
        b0[i] = x_limit_min[i]>(horiz[i]);
      }
      for (uint8_t i=0; i<8; i++)
        horiz_weight[i] = b3[i] ? horiz_weight[i]:0; // x7 = keep x7 where b3=true (over max)
      for (uint8_t i=0; i<8; i++)
        horiz_weight[i] = (!b0[i]) ? horiz_weight[i]:0; // x0 = x7 where b0=false (below min)
      // keep horizontal weights where out of limit, otherwise zero

      for (uint8_t i=0; i<8; i++)
      {
        // combine vertical and horizontal offset things
        const int32_t offs=vert[i]*src_pitch+horiz_offset_x1[i]+i*SMAG;
        // for 8 bit: _mm_insert_epi16 is split to 00FF (offs) and FF00 (offs)
        // for 16 bit: _mm_insert_epi32 is split to 0000FFFF (offs) and FFFF0000 (offs+1)
		curr_0[i] = (int32_t)srcp[offs];				// lo FFFF from 
		bottom_0[i] = (int32_t)srcp2[offs];				// next line
		if (horiz_weight[i]!=0)
		{
			curr_1[i] = (int32_t)srcp[offs+1];
			bottom_1[i] = (int32_t)srcp2[offs+1];		// next line
		}
		else
		{
			curr_1[i] = curr_0[i];
			bottom_1[i] = bottom_0[i];
		}
      }

      // curr = curr_0 * (1 - x0/128) + curr_1 * (x0/128)
      // bottom = bottom_0 * (1 - x0/128) + bottom_1 * (x0/128)
      for (int i=0; i<8; i++)
      {
        const int32_t a=horiz_weight[i],b=ARITH_ONE-a;

        curr[i] = ((curr_0[i]*b+curr_1[i]*a)+ARITH_ROUNDER) >> ARITH_BITS;
        bottom[i] = ((bottom_0[i]*b+bottom_1[i]*a)+ARITH_ROUNDER) >> ARITH_BITS;
      }

      // result = result * (1 - vert_weight_x4/128) + x1 * (vert_weight_x4/128)
      for (int i=0; i<8; i++)
      {
        const int32_t a=vert_weight[i],b=ARITH_ONE-a;
        result[i] = ((curr[i]*b+bottom[i]*a)+ARITH_ROUNDER) >> ARITH_BITS;
      }

      // clamp pixel min max
      for (int i=0; i<8; i++)
        result[i] = min(max(result[i],0),pixel_max);

      for (int i=0; i<8; i++)
        dst[x+i]=result[i];

      // preload for next loop
      for (int i=0; i<8; i++)
      {
        edge_left[i]=edgeptr[x+i+8-1];
        edge_right[i]=edgeptr[x+i+8+1];
      }
    }
	
	//Last 8 full raw
	if (width_m8)
    {
      for (uint8_t i=0; i<8; i++)
      {
        // depth is -128..127, src is scaled up to give mul result of 30 bits
        // we are shifting it back by 12 to get a 7-bit fractional integer arithmetic
        horiz[i]=((edge_left[i]-edge_right[i])*depth) >> 14; // depth scaled left-right
        vert[i]=((edgprev_ptr[beforelastx+i]-edgnext_ptr[beforelastx+i])*depthV) >> 14; // depthV scaled top-bottom
      }
      // guard vertical offsets
      for (uint8_t i=0; i<8; i++)
        vert[i]=max(min(vert[i],y_limit_max),y_limit_min);

      for (uint8_t i=0; i<8; i++)
      {
        // remainder of the division by 128 (or 32 if it was shifted left by 2 above)
        horiz_weight[i]=(horiz[i] << SMAGL) & 0x7F; // fractional part: for fine weighting
        vert_weight[i]=(vert[i]  << SMAGL) & 0x7F;
        horiz[i] >>= (7-SMAGL); // integer part: the offset itself
        vert[i] >>= (7-SMAGL); // shift by 7 (or 5); division by 128 (or 32)
      }

      // horizontal things
      for (uint8_t i=0; i<8; i++)
        horiz[i] += beforelastx << SMAGL;

      // guard horizontal offsets min/max
      for (uint8_t i=0; i<8; i++)
        horiz_offset_x1[i]=max(min(x_limit_max[i],horiz[i]),x_limit_min[i]);

      // mask out out-of-screen offset weights
      for (uint8_t i=0; i<8; i++)
      {
        b3[i] = x_limit_max[i]>(horiz[i]);
        b0[i] = x_limit_min[i]>(horiz[i]);
      }
      for (uint8_t i=0; i<8; i++)
        horiz_weight[i] = b3[i] ? horiz_weight[i]:0; // x7 = keep x7 where b3=true (over max)
      for (uint8_t i=0; i<8; i++)
        horiz_weight[i] = (!b0[i]) ? horiz_weight[i]:0; // x0 = x7 where b0=false (below min)
      // keep horizontal weights where out of limit, otherwise zero

      for (uint8_t i=0; i<8; i++)
      {
        // combine vertical and horizontal offset things
        const int32_t offs=vert[i]*src_pitch+horiz_offset_x1[i]+i*SMAG;
        // for 8 bit: _mm_insert_epi16 is split to 00FF (offs) and FF00 (offs)
        // for 16 bit: _mm_insert_epi32 is split to 0000FFFF (offs) and FFFF0000 (offs+1)
		curr_0[i] = (int32_t)srcp[offs];				// lo FFFF from 
		bottom_0[i] = (int32_t)srcp2[offs];				// next line
		if (horiz_weight[i]!=0)
		{
			curr_1[i] = (int32_t)srcp[offs+1];
			bottom_1[i] = (int32_t)srcp2[offs+1];		// next line
		}
		else
		{
			curr_1[i] = curr_0[i];
			bottom_1[i] = bottom_0[i];
		}
      }

      // curr = curr_0 * (1 - x0/128) + curr_1 * (x0/128)
      // bottom = bottom_0 * (1 - x0/128) + bottom_1 * (x0/128)
      for (int i=0; i<8; i++)
      {
        const int32_t a=horiz_weight[i],b=ARITH_ONE-a;

        curr[i] = ((curr_0[i]*b+curr_1[i]*a)+ARITH_ROUNDER) >> ARITH_BITS;
        bottom[i] = ((bottom_0[i]*b+bottom_1[i]*a)+ARITH_ROUNDER) >> ARITH_BITS;
      }

      // result = result * (1 - vert_weight_x4/128) + x1 * (vert_weight_x4/128)
      for (int i=0; i<8; i++)
      {
        const int32_t a=vert_weight[i],b=ARITH_ONE-a;
        result[i] = ((curr[i]*b+bottom[i]*a)+ARITH_ROUNDER) >> ARITH_BITS;
      }

      // clamp pixel min max
      for (int i=0; i<8; i++)
        result[i] = min(max(result[i],0),pixel_max);

      for (int i=0; i<8; i++)
        dst[beforelastx+i]=result[i];

      // preload for last loop
      for (int i=0; i<(width_left8-1); i++)
      {
        edge_left[i]=edgeptr[lastx+i-1];
        edge_right[i]=edgeptr[lastx+i+1];
      }
	  edge_left[width_left8-1]=edgeptr[lastx+width_left8-2];
	  edge_right[width_left8-1]=edgeptr[lastx+width_left8-1];
    }

	// Last pixels

    for (uint8_t i=0; i<width_left8; i++)
    {
      // depth is -128..127, src is scaled up to give mul result of 30 bits
      // we are shifting it back by 12 to get a 7-bit fractional integer arithmetic
      horiz[i]=((edge_left[i]-edge_right[i])*depth) >> 14; // depth scaled left-right
      vert[i]=((edgprev_ptr[lastx+i]-edgnext_ptr[lastx+i])*depthV) >> 14; // depthV scaled top-bottom
    }
    // guard vertical offsets
    for (uint8_t i=0; i<width_left8; i++)
      vert[i]=max(min(vert[i],y_limit_max),y_limit_min);

    for (uint8_t i=0; i<width_left8; i++)
    {
      // remainder of the division by 128 (or 32 if it was shifted left by 2 above)
      horiz_weight[i]=(horiz[i] << SMAGL) & 0x7F; // fractional part: for fine weighting
      vert_weight[i]=(vert[i]  << SMAGL) & 0x7F;
      horiz[i] >>= (7-SMAGL); // integer part: the offset itself
      vert[i] >>= (7-SMAGL); // shift by 7 (or 5); division by 128 (or 32)
    }

    // horizontal things
    for (uint8_t i=0; i<width_left8; i++)
      horiz[i] += lastx << SMAGL;

    // guard horizontal offsets min/max
    for (uint8_t i=0; i<width_left8; i++)
      horiz_offset_x1[i]=max(min(x_limit_max[i],horiz[i]),x_limit_min[i]);

    // mask out out-of-screen offset weights
    for (uint8_t i=0; i<width_left8; i++)
    {
      b3[i] = x_limit_max[i]>(horiz[i]);
      b0[i] = x_limit_min[i]>(horiz[i]);
    }
    for (uint8_t i=0; i<width_left8; i++)
      horiz_weight[i] = b3[i] ? horiz_weight[i]:0; // x7 = keep x7 where b3=true (over max)
    for (uint8_t i=0; i<width_left8; i++)
      horiz_weight[i] = (!b0[i]) ? horiz_weight[i]:0; // x0 = x7 where b0=false (below min)
    // keep horizontal weights where out of limit, otherwise zero

    for (uint8_t i=0; i<width_left8; i++)
    {
      // combine vertical and horizontal offset things
      const int32_t offs=vert[i]*src_pitch+horiz_offset_x1[i]+i*SMAG;
      // for 8 bit: _mm_insert_epi16 is split to 00FF (offs) and FF00 (offs)
      // for 16 bit: _mm_insert_epi32 is split to 0000FFFF (offs) and FFFF0000 (offs+1)
	  curr_0[i] = (int32_t)srcp[offs];				// lo FFFF from 
	  bottom_0[i] = (int32_t)srcp2[offs];				// next line
	  if (horiz_weight[i]!=0)
	  {
		curr_1[i] = (int32_t)srcp[offs+1];
		bottom_1[i] = (int32_t)srcp2[offs+1];		// next line
	  }
	  else
	  {
		curr_1[i] = curr_0[i];
		bottom_1[i] = bottom_0[i];
	  }
    }

    // curr = curr_0 * (1 - x0/128) + curr_1 * (x0/128)
    // bottom = bottom_0 * (1 - x0/128) + bottom_1 * (x0/128)
    for (int i=0; i<width_left8; i++)
    {
      const int32_t a=horiz_weight[i],b=ARITH_ONE-a;

      curr[i] = ((curr_0[i]*b+curr_1[i]*a)+ARITH_ROUNDER) >> ARITH_BITS;
      bottom[i] = ((bottom_0[i]*b+bottom_1[i]*a)+ARITH_ROUNDER) >> ARITH_BITS;
    }

    // result = result * (1 - vert_weight_x4/128) + x1 * (vert_weight_x4/128)
    for (int i=0; i<width_left8; i++)
    {
      const int32_t a=vert_weight[i],b=ARITH_ONE-a;
      result[i] = ((curr[i]*b+bottom[i]*a)+ARITH_ROUNDER) >> ARITH_BITS;
    }

    // clamp pixel min max
    for (int i=0; i<width_left8; i++)
      result[i] = min(max(result[i],0),pixel_max);

    for (int i=0; i<width_left8; i++)
      dst[lastx+i]=result[i];

	// Finish line
    srcp += src_pitch*SMAG; // 180313
    srcp2 += src_pitch*SMAG;// 180313
    edgeptr += edge_pitch;
    dstp += dst_pitch;
  }
}


// warp0: SMAGL is 0
// warp2: SMAGL is 2 called from aWarp4
// uint8_t or uint16_t
template<int SMAGL,typename pixel_t>
static void warp_c_MT(const unsigned char *srcp8,const unsigned char *edgep8,unsigned char *dstp8,const int32_t src_pitch_,
  const int32_t edge_pitch_,const int32_t dst_pitch_,const int32_t width,const int32_t height,int depth,int depthV,
  const uint8_t bits_per_sample,const int32_t ymin,const int32_t ymax)
{
  const int SMAG = 1 << SMAGL; // 180313

  const pixel_t *srcp = (const pixel_t *)(srcp8+(ymin*SMAG*src_pitch_));
  const pixel_t *srcp2 = (const pixel_t *)(srcp8+((ymin*SMAG+1)*src_pitch_));
  const pixel_t *edgeptr = (const pixel_t *)(edgep8+(ymin*edge_pitch_));
  pixel_t *dstp = (pixel_t *)(dstp8+(ymin*dst_pitch_));

  const int32_t src_pitch = src_pitch_/sizeof(pixel_t);
  const int32_t edge_pitch = edge_pitch_/sizeof(pixel_t);
  const int32_t dst_pitch = dst_pitch_/sizeof(pixel_t);

  const int wmod8 = (width >> 3) << 3;
  const int lastx = ((width&7)!=0) ? wmod8 : ((wmod8>8) ? wmod8-8:0);
  const int beforelastx = (lastx>8) ? lastx-8:0;

  const int32_t c = width-1;
  const bool width_m8 = (width>8);
  const int width_m16 = (width>16) ? ((int)width)-16:0;
  const int width_left8 = (int)width-lastx;

  const int32_t x_limit_min[8] = {0*SMAG,-1*SMAG,-2*SMAG,-3*SMAG,-4*SMAG,-5*SMAG,-6*SMAG,-7*SMAG};
  const int32_t x_limit_max[8] = {c*SMAG,(c-1)*SMAG,(c-2)*SMAG,(c-3)*SMAG,(c-4)*SMAG,(c-5)*SMAG,(c-6)*SMAG,(c-7)*SMAG};

  const int32_t pixel_max = (1 << bits_per_sample)-1;

  const int ARITH_BITS = 7;
  const int ARITH_ONE = (1 << ARITH_BITS); // 128
  const int ARITH_ROUNDER = (1 << (ARITH_BITS - 1)); // 64

  // depth is 8 bits, scale up to always have 30 bit result
  // bits_per_sample  diff of two uint_16   depth bitdepth   result bitdepth
  //                                        mul'd depth bd   max safe result bd
  //        16               17                    8            17+8=25
  //                                               13           17+13=30
  //        14               15                    8            15+8=23
  //                                               15           15+15=30
  //        12               13                    8            13+8=21
  //                                               17           13+17=30
  //        10               11                    8            11+8=19
  //                                               19           11+19=30
  //         8                9                    8             9+8=17  (like at 8 bit pixels, but there we shift the pixels by 7 instead of depthV )
  //                    diff shl7: 16 bits         8            16+8=24

  // good for 8 bit
  depth <<= (21-bits_per_sample);
  depthV <<= (21-bits_per_sample);

  for (int32_t y=ymin; y<ymax; y++)
  {
    const int32_t y_limit_min = -y*ARITH_ONE;
    const int32_t y_limit_max = (height-1-y)*ARITH_ONE -1;
    const int32_t edg_pitchp = (y!=0) ? -edge_pitch:0;
    const int32_t edg_pitchn = (y!=(height-1)) ? edge_pitch:0;

    const pixel_t *edgprev_ptr=edgeptr,*edgnext_ptr=edgeptr;
    pixel_t *dst=dstp;

    edgprev_ptr += edg_pitchp;
    edgnext_ptr += edg_pitchn;

    int32_t edge_right[8],edge_left[8];
	
	if (width_m8)
	{
		for (uint8_t i=1; i<8; i++)
		{
			edge_left[i]=edgeptr[i-1];
			edge_right[i]=edgeptr[i+1];
		}
		edge_left[0]=edge_left[1];
		edge_right[0]=edgeptr[1];
	}
	else
	{
		if (width>2)
		{
			for (uint8_t i=1; i<(width-1); i++)
			{
				edge_left[i]=edgeptr[i-1];
				edge_right[i]=edgeptr[i+1];
			}
			edge_left[0]=edge_left[1];
			edge_right[0]=edgeptr[1];
			edge_left[width-1]=edgeptr[width-2];
			edge_right[width-1]=edgeptr[width-1];
		}
		else
		{
			if (width==2)
			{
				edge_left[0]=edgeptr[0];
				edge_right[0]=edgeptr[1];
				edge_left[1]=edgeptr[0];
				edge_right[1]=edgeptr[1];
			}
			else
			{
				edge_left[0]=edgeptr[0];
				edge_right[0]=edgeptr[0];
			}
		}
	}

    int32_t vert[8], horiz[8];
    int32_t horiz_weight[8];
    int32_t vert_weight[8];
    int32_t horiz_offset_x1[8];
    int32_t curr_0[8],curr_1[8];
    int32_t bottom_0[8],bottom_1[8];
    int32_t curr[8],bottom[8];
    int32_t result[8];
    bool b0[8],b3[8];

	for (int x=0; x<width_m16; x+=8)
    {
      for (uint8_t i=0; i<8; i++)
      {
        // depth is -128..127, src is scaled up to give mul result of 30 bits
        // we are shifting it back by 12 to get a 7-bit fractional integer arithmetic
        horiz[i]=((edge_left[i]-edge_right[i])*depth) >> 14; // depth scaled left-right
        vert[i]=((edgprev_ptr[x+i]-edgnext_ptr[x+i])*depthV) >> 14; // depthV scaled top-bottom
      }
      // guard vertical offsets
      for (uint8_t i=0; i<8; i++)
        vert[i]=max(min(vert[i],y_limit_max),y_limit_min);

      for (uint8_t i=0; i<8; i++)
      {
        // remainder of the division by 128 (or 32 if it was shifted left by 2 above)
        horiz_weight[i]=(horiz[i] << SMAGL) & 0x7F; // fractional part: for fine weighting
        vert_weight[i]=(vert[i]  << SMAGL) & 0x7F;
        horiz[i] >>= (7-SMAGL); // integer part: the offset itself
        vert[i] >>= (7-SMAGL); // shift by 7 (or 5); division by 128 (or 32)
      }

      // horizontal things
      for (uint8_t i=0; i<8; i++)
        horiz[i] += x << SMAGL;

      // guard horizontal offsets min/max
      for (uint8_t i=0; i<8; i++)
        horiz_offset_x1[i]=max(min(x_limit_max[i],horiz[i]),x_limit_min[i]);

      // mask out out-of-screen offset weights
      for (uint8_t i=0; i<8; i++)
      {
        b3[i] = x_limit_max[i]>(horiz[i]);
        b0[i] = x_limit_min[i]>(horiz[i]);
      }
      for (uint8_t i=0; i<8; i++)
        horiz_weight[i] = b3[i] ? horiz_weight[i]:0; // x7 = keep x7 where b3=true (over max)
      for (uint8_t i=0; i<8; i++)
        horiz_weight[i] = (!b0[i]) ? horiz_weight[i]:0; // x0 = x7 where b0=false (below min)
      // keep horizontal weights where out of limit, otherwise zero

      for (uint8_t i=0; i<8; i++)
      {
        // combine vertical and horizontal offset things
        const int32_t offs=vert[i]*src_pitch+horiz_offset_x1[i]+i*SMAG;
        // for 8 bit: _mm_insert_epi16 is split to 00FF (offs) and FF00 (offs)
        // for 16 bit: _mm_insert_epi32 is split to 0000FFFF (offs) and FFFF0000 (offs+1)
		curr_0[i] = (int32_t)srcp[offs];				// lo FFFF from 
		bottom_0[i] = (int32_t)srcp2[offs];				// next line
		if (horiz_weight[i]!=0)
		{
			curr_1[i] = (int32_t)srcp[offs+1];
			bottom_1[i] = (int32_t)srcp2[offs+1];		// next line
		}
		else
		{
			curr_1[i] = curr_0[i];
			bottom_1[i] = bottom_0[i];
		}
      }

      // curr = curr_0 * (1 - x0/128) + curr_1 * (x0/128)
      // bottom = bottom_0 * (1 - x0/128) + bottom_1 * (x0/128)
      for (int i=0; i<8; i++)
      {
        const int32_t a=horiz_weight[i],b=ARITH_ONE-a;

        curr[i] = ((curr_0[i]*b+curr_1[i]*a)+ARITH_ROUNDER) >> ARITH_BITS;
        bottom[i] = ((bottom_0[i]*b+bottom_1[i]*a)+ARITH_ROUNDER) >> ARITH_BITS;
      }

      // result = result * (1 - vert_weight_x4/128) + x1 * (vert_weight_x4/128)
      for (int i=0; i<8; i++)
      {
        const int32_t a=vert_weight[i],b=ARITH_ONE-a;
        result[i] = ((curr[i]*b+bottom[i]*a)+ARITH_ROUNDER) >> ARITH_BITS;
      }

      // clamp pixel min max
      for (int i=0; i<8; i++)
        result[i] = min(max(result[i],0),pixel_max);

      for (int i=0; i<8; i++)
        dst[x+i]=result[i];

      // preload for next loop
      for (int i=0; i<8; i++)
      {
        edge_left[i]=edgeptr[x+i+8-1];
        edge_right[i]=edgeptr[x+i+8+1];
      }
    }
	
	//Last 8 full raw
	if (width_m8)
    {
      for (uint8_t i=0; i<8; i++)
      {
        // depth is -128..127, src is scaled up to give mul result of 30 bits
        // we are shifting it back by 12 to get a 7-bit fractional integer arithmetic
        horiz[i]=((edge_left[i]-edge_right[i])*depth) >> 14; // depth scaled left-right
        vert[i]=((edgprev_ptr[beforelastx+i]-edgnext_ptr[beforelastx+i])*depthV) >> 14; // depthV scaled top-bottom
      }
      // guard vertical offsets
      for (uint8_t i=0; i<8; i++)
        vert[i]=max(min(vert[i],y_limit_max),y_limit_min);

      for (uint8_t i=0; i<8; i++)
      {
        // remainder of the division by 128 (or 32 if it was shifted left by 2 above)
        horiz_weight[i]=(horiz[i] << SMAGL) & 0x7F; // fractional part: for fine weighting
        vert_weight[i]=(vert[i]  << SMAGL) & 0x7F;
        horiz[i] >>= (7-SMAGL); // integer part: the offset itself
        vert[i] >>= (7-SMAGL); // shift by 7 (or 5); division by 128 (or 32)
      }

      // horizontal things
      for (uint8_t i=0; i<8; i++)
        horiz[i] += beforelastx << SMAGL;

      // guard horizontal offsets min/max
      for (uint8_t i=0; i<8; i++)
        horiz_offset_x1[i]=max(min(x_limit_max[i],horiz[i]),x_limit_min[i]);

      // mask out out-of-screen offset weights
      for (uint8_t i=0; i<8; i++)
      {
        b3[i] = x_limit_max[i]>(horiz[i]);
        b0[i] = x_limit_min[i]>(horiz[i]);
      }
      for (uint8_t i=0; i<8; i++)
        horiz_weight[i] = b3[i] ? horiz_weight[i]:0; // x7 = keep x7 where b3=true (over max)
      for (uint8_t i=0; i<8; i++)
        horiz_weight[i] = (!b0[i]) ? horiz_weight[i]:0; // x0 = x7 where b0=false (below min)
      // keep horizontal weights where out of limit, otherwise zero

      for (uint8_t i=0; i<8; i++)
      {
        // combine vertical and horizontal offset things
        const int32_t offs=vert[i]*src_pitch+horiz_offset_x1[i]+i*SMAG;
        // for 8 bit: _mm_insert_epi16 is split to 00FF (offs) and FF00 (offs)
        // for 16 bit: _mm_insert_epi32 is split to 0000FFFF (offs) and FFFF0000 (offs+1)
		curr_0[i] = (int32_t)srcp[offs];				// lo FFFF from 
		bottom_0[i] = (int32_t)srcp2[offs];				// next line
		if (horiz_weight[i]!=0)
		{
			curr_1[i] = (int32_t)srcp[offs+1];
			bottom_1[i] = (int32_t)srcp2[offs+1];		// next line
		}
		else
		{
			curr_1[i] = curr_0[i];
			bottom_1[i] = bottom_0[i];
		}
      }

      // curr = curr_0 * (1 - x0/128) + curr_1 * (x0/128)
      // bottom = bottom_0 * (1 - x0/128) + bottom_1 * (x0/128)
      for (int i=0; i<8; i++)
      {
        const int32_t a=horiz_weight[i],b=ARITH_ONE-a;

        curr[i] = ((curr_0[i]*b+curr_1[i]*a)+ARITH_ROUNDER) >> ARITH_BITS;
        bottom[i] = ((bottom_0[i]*b+bottom_1[i]*a)+ARITH_ROUNDER) >> ARITH_BITS;
      }

      // result = result * (1 - vert_weight_x4/128) + x1 * (vert_weight_x4/128)
      for (int i=0; i<8; i++)
      {
        const int32_t a=vert_weight[i],b=ARITH_ONE-a;
        result[i] = ((curr[i]*b+bottom[i]*a)+ARITH_ROUNDER) >> ARITH_BITS;
      }

      // clamp pixel min max
      for (int i=0; i<8; i++)
        result[i] = min(max(result[i],0),pixel_max);

      for (int i=0; i<8; i++)
        dst[beforelastx+i]=result[i];

      // preload for last loop
      for (int i=0; i<(width_left8-1); i++)
      {
        edge_left[i]=edgeptr[lastx+i-1];
        edge_right[i]=edgeptr[lastx+i+1];
      }
	  edge_left[width_left8-1]=edgeptr[lastx+width_left8-2];
	  edge_right[width_left8-1]=edgeptr[lastx+width_left8-1];
    }
	

	// Last pixels

    for (uint8_t i=0; i<width_left8; i++)
    {
      // depth is -128..127, src is scaled up to give mul result of 30 bits
      // we are shifting it back by 12 to get a 7-bit fractional integer arithmetic
      horiz[i]=((edge_left[i]-edge_right[i])*depth) >> 14; // depth scaled left-right
      vert[i]=((edgprev_ptr[lastx+i]-edgnext_ptr[lastx+i])*depthV) >> 14; // depthV scaled top-bottom
    }
    // guard vertical offsets
    for (uint8_t i=0; i<width_left8; i++)
      vert[i]=max(min(vert[i],y_limit_max),y_limit_min);

    for (uint8_t i=0; i<width_left8; i++)
    {
      // remainder of the division by 128 (or 32 if it was shifted left by 2 above)
      horiz_weight[i]=(horiz[i] << SMAGL) & 0x7F; // fractional part: for fine weighting
      vert_weight[i]=(vert[i]  << SMAGL) & 0x7F;
      horiz[i] >>= (7-SMAGL); // integer part: the offset itself
      vert[i] >>= (7-SMAGL); // shift by 7 (or 5); division by 128 (or 32)
    }

    // horizontal things
    for (uint8_t i=0; i<width_left8; i++)
      horiz[i] += lastx << SMAGL;

    // guard horizontal offsets min/max
    for (uint8_t i=0; i<width_left8; i++)
      horiz_offset_x1[i]=max(min(x_limit_max[i],horiz[i]),x_limit_min[i]);

    // mask out out-of-screen offset weights
    for (uint8_t i=0; i<width_left8; i++)
    {
      b3[i] = x_limit_max[i]>(horiz[i]);
      b0[i] = x_limit_min[i]>(horiz[i]);
    }
    for (uint8_t i=0; i<width_left8; i++)
      horiz_weight[i] = b3[i] ? horiz_weight[i]:0; // x7 = keep x7 where b3=true (over max)
    for (uint8_t i=0; i<width_left8; i++)
      horiz_weight[i] = (!b0[i]) ? horiz_weight[i]:0; // x0 = x7 where b0=false (below min)
    // keep horizontal weights where out of limit, otherwise zero

    for (uint8_t i=0; i<width_left8; i++)
    {
      // combine vertical and horizontal offset things
      const int32_t offs=vert[i]*src_pitch+horiz_offset_x1[i]+i*SMAG;
      // for 8 bit: _mm_insert_epi16 is split to 00FF (offs) and FF00 (offs)
      // for 16 bit: _mm_insert_epi32 is split to 0000FFFF (offs) and FFFF0000 (offs+1)
	  curr_0[i] = (int32_t)srcp[offs];				// lo FFFF from 
	  bottom_0[i] = (int32_t)srcp2[offs];				// next line
	  if (horiz_weight[i]!=0)
	  {
		curr_1[i] = (int32_t)srcp[offs+1];
		bottom_1[i] = (int32_t)srcp2[offs+1];		// next line
	  }
	  else
	  {
		curr_1[i] = curr_0[i];
		bottom_1[i] = bottom_0[i];
	  }
    }

    // curr = curr_0 * (1 - x0/128) + curr_1 * (x0/128)
    // bottom = bottom_0 * (1 - x0/128) + bottom_1 * (x0/128)
    for (int i=0; i<width_left8; i++)
    {
      const int32_t a=horiz_weight[i],b=ARITH_ONE-a;

      curr[i] = ((curr_0[i]*b+curr_1[i]*a)+ARITH_ROUNDER) >> ARITH_BITS;
      bottom[i] = ((bottom_0[i]*b+bottom_1[i]*a)+ARITH_ROUNDER) >> ARITH_BITS;
    }

    // result = result * (1 - vert_weight_x4/128) + x1 * (vert_weight_x4/128)
    for (int i=0; i<width_left8; i++)
    {
      const int32_t a=vert_weight[i],b=ARITH_ONE-a;
      result[i] = ((curr[i]*b+bottom[i]*a)+ARITH_ROUNDER) >> ARITH_BITS;
    }

    // clamp pixel min max
    for (int i=0; i<width_left8; i++)
      result[i] = min(max(result[i],0),pixel_max);

    for (int i=0; i<width_left8; i++)
      dst[lastx+i]=result[i];

	// Finish line
    srcp += src_pitch*SMAG; // 180313
    srcp2 += src_pitch*SMAG;// 180313
    edgeptr += edge_pitch;
    dstp += dst_pitch;
  }
}


// minimum sse4. _mm_mullo_epi32, _mm_insert_epi32, etc...
// warp0: SMAGL is 0, call with warp<0,
// warp2: SMAGL is 2, call with warp called from aWarp4
// uint8_t or uint16_t
template<int SMAGL, bool lessthan16bits>
#if defined(CLANG)
__attribute__((__target__("sse4.1")))
#endif
static void warp_u16_sse41_core(const unsigned char *srcp8,const unsigned char *edgep8,unsigned char *dstp8,const int32_t src_pitch_,
  const int32_t edge_pitch_,const int32_t dst_pitch_,const int32_t width,const int32_t height,int depth,int depthV,
  const uint8_t bits_per_sample)
{
  const uint16_t *srcp = (const uint16_t *)srcp8;
  const uint16_t *srcp2 = (const uint16_t *)(srcp8+src_pitch_);
  const uint16_t *edgeptr = (const uint16_t *)edgep8;
  uint16_t *dstp = (uint16_t *)dstp8;

  const int32_t src_pitch = src_pitch_ >> 1;
  const int32_t edge_pitch = edge_pitch_ >> 1;
  const int32_t dst_pitch = dst_pitch_ >> 1;

  const int SMAG = 1 << SMAGL; // 180313

  const int lastx = ((width-1)>>3)<<3;
  const int last_i = width-1-lastx;

  const __m128i mask_right = _mm_cmpgt_epi16(_mm_setr_epi16(0,1,2,3,4,5,6,7),_mm_set1_epi16(last_i-1));

  const int32_t c=width-1;

  // xlimits: 16 bits
  const __m128i x_limit_min = _mm_setr_epi16(0*SMAG,-1*SMAG,-2*SMAG,-3*SMAG,-4*SMAG,-5*SMAG,-6*SMAG,-7*SMAG);
  const __m128i x_limit_max = _mm_setr_epi16(c*SMAG,(c-1)*SMAG,(c-2)*SMAG,(c-3)*SMAG,(c-4)*SMAG,(c-5)*SMAG,(c-6)*SMAG,(c-7)*SMAG);

  const __m128i pixel_max = _mm_set1_epi16((1 << bits_per_sample)-1);

  const int ARITH_BITS = 7;
  const int ARITH_ONE = (1 << ARITH_BITS); // 128
  const int ARITH_ROUNDER = (1 << (ARITH_BITS - 1)); // 64

  // depth is 8 bits, scale up to always have 30 bit result
  // bits_per_sample  diff of two uint_16   depth bitdepth   result bitdepth
  //                                        mul'd depth bd   max safe result bd
  //        16               17                    8            17+8=25
  //                                               13           17+13=30
  //        14               15                    8            15+8=23
  //                                               15           15+15=30
  //        12               13                    8            13+8=21
  //                                               17           13+17=30
  //        10               11                    8            11+8=19
  //                                               19           11+19=30
  //         8                9                    8             9+8=17  (like at 8 bit pixels, but there we shift the pixels by 7 instead of depthV )
  //                    diff shl7: 16 bits         8            16+8=24

  depth <<= (21-bits_per_sample);
  depthV <<= (21-bits_per_sample);

  const __m128i depth128 = _mm_set1_epi32(depth);
  const __m128i depthV128 = _mm_set1_epi32(depthV);
  const __m128i zero = _mm_setzero_si128();

  for (int32_t y=0; y<height; y++)
  {
    const __m128i y_limit_min = _mm_set1_epi32(-y*ARITH_ONE);
    const __m128i y_limit_max = _mm_set1_epi32((height-1-y)*ARITH_ONE -1);
    const int32_t edg_pitchp = (y!=0) ? -edge_pitch:0;
    const int32_t edg_pitchn = (y!=(height-1)) ? edge_pitch:0;

    const uint16_t *edgprev_ptr=edgeptr,*edgnext_ptr=edgeptr;
    uint16_t *dst = dstp;

    edgprev_ptr += edg_pitchp;
    edgnext_ptr += edg_pitchn;

    // fill leftmost (cannot do -1)
    __m128i edge_left = _mm_load_si128(reinterpret_cast<const __m128i *>(edgeptr)); // edgeptr - 1
    __m128i edge_leftmost = _mm_and_si128(edge_left,_mm_setr_epi16(-1,0,0,0,0,0,0,0)); // 0xFFFF
    edge_left = _mm_or_si128(_mm_slli_si128(edge_left,2),edge_leftmost); // shift 1 words, keep lo word

   // FIX 180318 PF: loadu instead of load.
	__m128i edge_right;

	if (lastx!=0)
	{
		edge_right = _mm_loadu_si128(reinterpret_cast<const __m128i *>(edgeptr+1));
	}
	else
	{
		edge_right = _mm_srli_si128(_mm_load_si128(reinterpret_cast<const __m128i *>(edgeptr)),2);
		edge_right = _mm_blendv_epi8(edge_right,_mm_set1_epi16(edgeptr[c]),mask_right);
	}

    // 8 pixel at a time (16 bytes, full 128 bit lane)
    // when 32 bit arithmetic needed we have to separate to low and high
    for (int x=0; x<width; x+=8) 
    {
      // FIX 180318 PF: depth instead of depthV in remark.
      // (left-right)*depth  >> 14
      __m128i edge_left_lo = _mm_unpacklo_epi16(edge_left,zero);
      __m128i edge_left_hi = _mm_unpackhi_epi16(edge_left,zero);
      __m128i edge_right_lo = _mm_unpacklo_epi16(edge_right,zero);
      __m128i edge_right_hi = _mm_unpackhi_epi16(edge_right,zero);

      __m128i horiz_lo = _mm_srai_epi32(_mm_mullo_epi32(_mm_sub_epi32(edge_left_lo,edge_right_lo),depth128),14);
      __m128i horiz_hi = _mm_srai_epi32(_mm_mullo_epi32(_mm_sub_epi32(edge_left_hi,edge_right_hi),depth128),14);

      // (bottom-top)*depthV  >> 14
      __m128i edge_prev = _mm_load_si128(reinterpret_cast<const __m128i *>(edgprev_ptr+x));
      __m128i edge_next = _mm_load_si128(reinterpret_cast<const __m128i *>(edgnext_ptr+x));
      __m128i edge_prev_lo = _mm_unpacklo_epi16(edge_prev,zero);
      __m128i edge_prev_hi = _mm_unpackhi_epi16(edge_prev,zero);
      __m128i edge_next_lo = _mm_unpacklo_epi16(edge_next,zero);
      __m128i edge_next_hi = _mm_unpackhi_epi16(edge_next,zero);

      __m128i vert_lo = _mm_srai_epi32(_mm_mullo_epi32(_mm_sub_epi32(edge_prev_lo,edge_next_lo),depthV128),14);
      __m128i vert_hi = _mm_srai_epi32(_mm_mullo_epi32(_mm_sub_epi32(edge_prev_hi,edge_next_hi),depthV128),14);

      // guard vertical offsets
      vert_lo = _mm_max_epi32(_mm_min_epi32(vert_lo,y_limit_max),y_limit_min);
      vert_hi = _mm_max_epi32(_mm_min_epi32(vert_hi,y_limit_max),y_limit_min);

      // 7-bit fractional part integer arithmetic

      // fractional part: for fine weighting
      const __m128i mask7F_32bit = _mm_set1_epi32(0x7F);
      __m128i horiz_lo_pre = horiz_lo;
      __m128i horiz_hi_pre = horiz_hi;
      __m128i vert_lo_pre = vert_lo;
      __m128i vert_hi_pre = vert_hi;
      if (SMAGL)
	  {
        // shift by 2; multiply by 4
        // FIX 180318 PF: slli instead of srli (when warp2).
        horiz_lo_pre = _mm_slli_epi32(horiz_lo_pre,SMAGL);
        horiz_hi_pre = _mm_slli_epi32(horiz_hi_pre,SMAGL);
        vert_lo_pre = _mm_slli_epi32(vert_lo_pre,SMAGL);
        vert_hi_pre = _mm_slli_epi32(vert_hi_pre,SMAGL);
      }
      __m128i horiz_weight = _mm_packs_epi32(_mm_and_si128(horiz_lo_pre, mask7F_32bit),_mm_and_si128(horiz_hi_pre, mask7F_32bit));
      __m128i vert_weight = _mm_packs_epi32(_mm_and_si128(vert_lo_pre, mask7F_32bit),_mm_and_si128(vert_hi_pre, mask7F_32bit));

      // integer part: the offset itself
      // FIX 180318 PF: No rounding. Same as C.
      horiz_lo = _mm_srai_epi32(horiz_lo,(7-SMAGL));
      horiz_hi = _mm_srai_epi32(horiz_hi,(7-SMAGL));
      __m128i horiz = _mm_packs_epi32(horiz_lo,horiz_hi); // signed 16 bits
      vert_lo = _mm_srai_epi32(vert_lo,7-SMAGL);
      vert_hi = _mm_srai_epi32(vert_hi,7-SMAGL);
      __m128i vert = _mm_packs_epi32(vert_lo,vert_hi);

      // horizontal things
      // add offset
      horiz = _mm_add_epi16(horiz,_mm_set1_epi16(x << SMAGL)); // still 16 bits
                                                         // guard horizontal offsets min/max
      __m128i horiz_offset = _mm_max_epi16(_mm_min_epi16(x_limit_max,horiz),x_limit_min);

      // mask out-of-screen offset weights
      horiz_weight = _mm_and_si128(horiz_weight,_mm_cmpgt_epi16(x_limit_max,horiz)); // mask out over max
      // FIX 180318 PF: change param order in andnot.
      horiz_weight = _mm_andnot_si128(_mm_cmpgt_epi16(x_limit_min,horiz),horiz_weight); // mask out below min

      // combine vertical and horizontal offset
      __m128i srcpitch_and_one = _mm_unpacklo_epi16(_mm_set1_epi16(src_pitch),_mm_set1_epi16(1));
      // const int32_t offs = (vert[i] * src_pitch) + (horiz_offset[i] * 1)     ?? + i; <- i offset later directly
      __m128i offs_lo = _mm_madd_epi16(_mm_unpacklo_epi16(vert,horiz_offset),srcpitch_and_one);
      __m128i offs_hi = _mm_madd_epi16(_mm_unpackhi_epi16(vert,horiz_offset),srcpitch_and_one);

      // read 2x8 pixels
      __m128i curr_01_lo = _mm_undefined_si128();
      __m128i curr_01_hi = _mm_undefined_si128();
      __m128i bottom_01_lo = _mm_undefined_si128();
      __m128i bottom_01_hi = _mm_undefined_si128();
      int offs;
      // lo
      // #0
      offs = _mm_cvtsi128_si32(offs_lo);
      offs_lo = _mm_srli_si128(offs_lo,4);

      // FIX 180318 PF: use *(uint32_t*)& everywhere (8x2 line)!.

      // stuff even and odd pixel pair, see later curr_0 and curr_1, bottom_0 and bottom_1
      curr_01_lo = _mm_insert_epi32(curr_01_lo,*(uint32_t *)&srcp[offs+0],0);
      bottom_01_lo = _mm_insert_epi32(bottom_01_lo,*(uint32_t *)&srcp2[offs+0],0);
      // #1
      offs = _mm_cvtsi128_si32(offs_lo);
      offs_lo = _mm_srli_si128(offs_lo,4);
      curr_01_lo = _mm_insert_epi32(curr_01_lo,*(uint32_t *)&srcp[offs+1*SMAG],1);
      bottom_01_lo = _mm_insert_epi32(bottom_01_lo,*(uint32_t *)&srcp2[offs+1*SMAG],1);
      // #2
      offs = _mm_cvtsi128_si32(offs_lo);
      offs_lo = _mm_srli_si128(offs_lo,4);
      curr_01_lo = _mm_insert_epi32(curr_01_lo,*(uint32_t *)&srcp[offs+2*SMAG],2);
      bottom_01_lo = _mm_insert_epi32(bottom_01_lo,*(uint32_t *)&srcp2[offs+2*SMAG],2);
      // #3
      offs = _mm_cvtsi128_si32(offs_lo);
      // not used anymore // offs_lo = _mm_srli_si128(offs_lo,4);
      curr_01_lo = _mm_insert_epi32(curr_01_lo,*(uint32_t *)&srcp[offs+3*SMAG],3);
      bottom_01_lo = _mm_insert_epi32(bottom_01_lo,*(uint32_t *)&srcp2[offs+3*SMAG],3);
      // high part, source offset is 4-7, target offset is 0-3 again
      // #4
      offs = _mm_cvtsi128_si32(offs_hi);
      offs_hi = _mm_srli_si128(offs_hi,4);
      curr_01_hi = _mm_insert_epi32(curr_01_hi,*(uint32_t *)&srcp[offs+4*SMAG],0);
      bottom_01_hi = _mm_insert_epi32(bottom_01_hi,*(uint32_t *)&srcp2[offs+4*SMAG],0);
      // #5
      offs = _mm_cvtsi128_si32(offs_hi);
      offs_hi = _mm_srli_si128(offs_hi,4);
      curr_01_hi = _mm_insert_epi32(curr_01_hi,*(uint32_t *)&srcp[offs+5*SMAG],1);
      bottom_01_hi = _mm_insert_epi32(bottom_01_hi,*(uint32_t *)&srcp2[offs+5*SMAG],1);
      // #6
      offs = _mm_cvtsi128_si32(offs_hi);
      offs_hi = _mm_srli_si128(offs_hi,4);
      curr_01_hi = _mm_insert_epi32(curr_01_hi,*(uint32_t *)&srcp[offs+6*SMAG],2);
      bottom_01_hi = _mm_insert_epi32(bottom_01_hi,*(uint32_t *)&srcp2[offs+6*SMAG],2);
      // #7
      offs = _mm_cvtsi128_si32(offs_hi);
      // not used anymore // offs_hi = _mm_srli_si128(offs_hi, 4);
      curr_01_hi = _mm_insert_epi32(curr_01_hi,*(uint32_t *)&srcp[offs+7*SMAG],3);
      bottom_01_hi = _mm_insert_epi32(bottom_01_hi,*(uint32_t *)&srcp2[offs+7*SMAG],3);

      // combine even and odds together
      __m128i mask0000FFFF = _mm_set1_epi32(0xFFFF);
      __m128i curr_0 = _mm_packus_epi32(_mm_and_si128(curr_01_lo,mask0000FFFF),_mm_and_si128(curr_01_hi,mask0000FFFF)); // evens
      __m128i curr_1 = _mm_packus_epi32(_mm_srli_epi32(curr_01_lo,16),_mm_srli_epi32(curr_01_hi,16)); // odds
      __m128i bottom_0 = _mm_packus_epi32(_mm_and_si128(bottom_01_lo,mask0000FFFF),_mm_and_si128(bottom_01_hi,mask0000FFFF)); // evens
      __m128i bottom_1 = _mm_packus_epi32(_mm_srli_epi32(bottom_01_lo,16),_mm_srli_epi32(bottom_01_hi,16)); // odds

      // calculate weighted averages of the four pixel groups
      // each pixel position has one vertical and one horizontal weight (0 to 127)
      __m128i one = _mm_set1_epi16(ARITH_ONE);
      __m128i rounder32bit = _mm_set1_epi32(ARITH_ROUNDER);
      __m128i shifter_to_signed = _mm_set1_epi16(-32768); // to allow signed mul for unsigned 16 bit

      // trick: convert to signed 16 bit (really this is not needed for 10-14 bits)
      if (!lessthan16bits)
      {
        curr_0 = _mm_sub_epi16(curr_0,shifter_to_signed);
        curr_1 = _mm_sub_epi16(curr_1,shifter_to_signed);
        bottom_0 = _mm_sub_epi16(bottom_0,shifter_to_signed);
        bottom_1 = _mm_sub_epi16(bottom_1,shifter_to_signed);
      }

      // curr = curr_0 * (1 - x0/128) + curr_1 * (x0/128)
      // bottom = bottom_0 * (1 - x0/128) + bottom_1 * (x0/128)
      __m128i inv_horiz_weight = _mm_sub_epi16(one,horiz_weight);
      
      __m128i curr_lo = _mm_madd_epi16(_mm_unpacklo_epi16(curr_0,curr_1),_mm_unpacklo_epi16(inv_horiz_weight,horiz_weight));
      __m128i curr_hi = _mm_madd_epi16(_mm_unpackhi_epi16(curr_0,curr_1),_mm_unpackhi_epi16(inv_horiz_weight,horiz_weight));
      curr_lo = _mm_srai_epi32(_mm_add_epi32(curr_lo,rounder32bit),ARITH_BITS);
      curr_hi = _mm_srai_epi32(_mm_add_epi32(curr_hi,rounder32bit),ARITH_BITS);
      // back to signed 16 bits
      __m128i curr = _mm_packs_epi32(curr_lo,curr_hi);

      __m128i bottom_lo = _mm_madd_epi16(_mm_unpacklo_epi16(bottom_0,bottom_1),_mm_unpacklo_epi16(inv_horiz_weight,horiz_weight));
      __m128i bottom_hi = _mm_madd_epi16(_mm_unpackhi_epi16(bottom_0,bottom_1),_mm_unpackhi_epi16(inv_horiz_weight,horiz_weight));
      bottom_lo = _mm_srai_epi32(_mm_add_epi32(bottom_lo,rounder32bit),ARITH_BITS);
      bottom_hi = _mm_srai_epi32(_mm_add_epi32(bottom_hi,rounder32bit),ARITH_BITS);
      // back to signed 16 bits
      __m128i bottom = _mm_packs_epi32(bottom_lo,bottom_hi);

      // result = curr * (1 - vert_weight/128) + bottom * (vert_weight/128)
      __m128i inv_vert_weight = _mm_sub_epi16(one,vert_weight);
      __m128i result_lo = _mm_madd_epi16(_mm_unpacklo_epi16(curr,bottom),_mm_unpacklo_epi16(inv_vert_weight,vert_weight));
      __m128i result_hi = _mm_madd_epi16(_mm_unpackhi_epi16(curr,bottom),_mm_unpackhi_epi16(inv_vert_weight,vert_weight));
      result_lo = _mm_srai_epi32(_mm_add_epi32(result_lo,rounder32bit),ARITH_BITS);
      result_hi = _mm_srai_epi32(_mm_add_epi32(result_hi,rounder32bit),ARITH_BITS);

      // combine clamp pixel min max

      // packs clamps -32768..32767 (0..65535 after going back to unsigned)
      __m128i result = _mm_packs_epi32(result_lo,result_hi);
      if (!lessthan16bits)
	  {
        // trick: convert to back to unsigned 16 bit (really this is not needed for 10-14 bits)
        result = _mm_add_epi16(result,shifter_to_signed);
      }
      if (lessthan16bits)
	  {
        // clamp to valid pixel range, not needed for exact 16 bit, since packs has done that
        result = _mm_min_epu16(result,pixel_max);
      }
      
      // for avs+ and 10-16bits pixels we can safely ignore range check, avs+ is guaranteed to have at least 32 bit alignment
      // we need here only align 16
      _mm_store_si128(reinterpret_cast<__m128i *>(dst+x),result);
      // if (x >= wmod8), store less bytes // not needed!

      // preload next 8 pixels
	  // prevent overread
	  if (x<lastx)
	  {
		edge_left = _mm_loadu_si128(reinterpret_cast<const __m128i *>(edgeptr+x+8-1));

		if ((x+8)<lastx)
		{
			edge_right = _mm_loadu_si128(reinterpret_cast<const __m128i *>(edgeptr+x+8+1));
		}
		else
		{
			edge_right = _mm_srli_si128(_mm_load_si128(reinterpret_cast<const __m128i *>(edgeptr+lastx)),2);
			edge_right = _mm_blendv_epi8(edge_right,_mm_set1_epi16(edgeptr[c]),mask_right);
		}
	  }
    }

    srcp += src_pitch*SMAG;
    srcp2 += src_pitch*SMAG;
    edgeptr += edge_pitch;
    dstp += dst_pitch;
  }
}


// minimum sse4. _mm_mullo_epi32, _mm_insert_epi32, etc...
// warp0: SMAGL is 0, call with warp<0,
// warp2: SMAGL is 2, call with warp called from aWarp4
// uint8_t or uint16_t
template<int SMAGL,bool lessthan16bits>
#if defined(CLANG)
__attribute__((__target__("sse4.1")))
#endif
static void warp_u16_sse41_core_MT(const unsigned char *srcp8,const unsigned char *edgep8,unsigned char *dstp8,const int32_t src_pitch_,
  const int32_t edge_pitch_,const int32_t dst_pitch_,const int32_t width,const int32_t height,int depth,int depthV,
  const uint8_t bits_per_sample,const int32_t ymin,const int32_t ymax)
{

  const int SMAG = 1 << SMAGL; // 180313

  const uint16_t *srcp = (const uint16_t *)(srcp8+(ymin*SMAG*src_pitch_));
  const uint16_t *srcp2 = (const uint16_t *)(srcp8+((ymin*SMAG+1)*src_pitch_));
  const uint16_t *edgeptr = (const uint16_t *)(edgep8+(ymin*edge_pitch_));
  uint16_t *dstp = (uint16_t *)(dstp8+(ymin*dst_pitch_));

  const int32_t src_pitch = src_pitch_ >> 1;
  const int32_t edge_pitch = edge_pitch_ >> 1;
  const int32_t dst_pitch = dst_pitch_ >> 1;

  const int lastx = ((width-1)>>3)<<3;
  const int last_i = width-1-lastx;

  const __m128i mask_right = _mm_cmpgt_epi16(_mm_setr_epi16(0,1,2,3,4,5,6,7),_mm_set1_epi16(last_i-1));

  const int32_t c=width-1;

  // xlimits: 16 bits
  const __m128i x_limit_min = _mm_setr_epi16(0*SMAG,-1*SMAG,-2*SMAG,-3*SMAG,-4*SMAG,-5*SMAG,-6*SMAG,-7*SMAG);
  const __m128i x_limit_max = _mm_setr_epi16(c*SMAG,(c-1)*SMAG,(c-2)*SMAG,(c-3)*SMAG,(c-4)*SMAG,(c-5)*SMAG,(c-6)*SMAG,(c-7)*SMAG);

  const __m128i pixel_max = _mm_set1_epi16((1 << bits_per_sample)-1);

  const int ARITH_BITS = 7;
  const int ARITH_ONE = (1 << ARITH_BITS); // 128
  const int ARITH_ROUNDER = (1 << (ARITH_BITS - 1)); // 64

  // depth is 8 bits, scale up to always have 30 bit result
  // bits_per_sample  diff of two uint_16   depth bitdepth   result bitdepth
  //                                        mul'd depth bd   max safe result bd
  //        16               17                    8            17+8=25
  //                                               13           17+13=30
  //        14               15                    8            15+8=23
  //                                               15           15+15=30
  //        12               13                    8            13+8=21
  //                                               17           13+17=30
  //        10               11                    8            11+8=19
  //                                               19           11+19=30
  //         8                9                    8             9+8=17  (like at 8 bit pixels, but there we shift the pixels by 7 instead of depthV )
  //                    diff shl7: 16 bits         8            16+8=24

  depth <<= (21-bits_per_sample);
  depthV <<= (21-bits_per_sample);

  const __m128i depth128 = _mm_set1_epi32(depth);
  const __m128i depthV128 = _mm_set1_epi32(depthV);
  const __m128i zero = _mm_setzero_si128();

  for (int32_t y=ymin; y<ymax; y++)
  {
    const __m128i y_limit_min = _mm_set1_epi32(-y*ARITH_ONE);
    const __m128i y_limit_max = _mm_set1_epi32((height-1-y)*ARITH_ONE -1);
    const int32_t edg_pitchp = (y!=0) ? -edge_pitch:0;
    const int32_t edg_pitchn = (y!=(height-1)) ? edge_pitch:0;

    const uint16_t *edgprev_ptr=edgeptr,*edgnext_ptr=edgeptr;
    uint16_t *dst = dstp;

    edgprev_ptr += edg_pitchp;
    edgnext_ptr += edg_pitchn;

    // fill leftmost (cannot do -1)
    __m128i edge_left = _mm_load_si128(reinterpret_cast<const __m128i *>(edgeptr)); // edgeptr - 1
    __m128i edge_leftmost = _mm_and_si128(edge_left,_mm_setr_epi16(-1,0,0,0,0,0,0,0)); // 0xFFFF
    edge_left = _mm_or_si128(_mm_slli_si128(edge_left,2),edge_leftmost); // shift 1 words, keep lo word

   // FIX 180318 PF: loadu instead of load.
	__m128i edge_right;

	if (lastx!=0)
	{
		edge_right = _mm_loadu_si128(reinterpret_cast<const __m128i *>(edgeptr+1));
	}
	else
	{
		edge_right = _mm_srli_si128(_mm_load_si128(reinterpret_cast<const __m128i *>(edgeptr)),2);
		edge_right = _mm_blendv_epi8(edge_right,_mm_set1_epi16(edgeptr[c]),mask_right);
	}

    // 8 pixel at a time (16 bytes, full 128 bit lane)
    // when 32 bit arithmetic needed we have to separate to low and high
    for (int x=0; x<width; x+=8) 
    {
      // FIX 180318 PF: depth instead of depthV in remark.
      // (left-right)*depth  >> 14
      __m128i edge_left_lo = _mm_unpacklo_epi16(edge_left,zero);
      __m128i edge_left_hi = _mm_unpackhi_epi16(edge_left,zero);
      __m128i edge_right_lo = _mm_unpacklo_epi16(edge_right,zero);
      __m128i edge_right_hi = _mm_unpackhi_epi16(edge_right,zero);

      __m128i horiz_lo = _mm_srai_epi32(_mm_mullo_epi32(_mm_sub_epi32(edge_left_lo,edge_right_lo),depth128),14);
      __m128i horiz_hi = _mm_srai_epi32(_mm_mullo_epi32(_mm_sub_epi32(edge_left_hi,edge_right_hi),depth128),14);

      // (bottom-top)*depthV  >> 14
      __m128i edge_prev = _mm_load_si128(reinterpret_cast<const __m128i *>(edgprev_ptr+x));
      __m128i edge_next = _mm_load_si128(reinterpret_cast<const __m128i *>(edgnext_ptr+x));
      __m128i edge_prev_lo = _mm_unpacklo_epi16(edge_prev,zero);
      __m128i edge_prev_hi = _mm_unpackhi_epi16(edge_prev,zero);
      __m128i edge_next_lo = _mm_unpacklo_epi16(edge_next,zero);
      __m128i edge_next_hi = _mm_unpackhi_epi16(edge_next,zero);

      __m128i vert_lo = _mm_srai_epi32(_mm_mullo_epi32(_mm_sub_epi32(edge_prev_lo,edge_next_lo),depthV128),14);
      __m128i vert_hi = _mm_srai_epi32(_mm_mullo_epi32(_mm_sub_epi32(edge_prev_hi,edge_next_hi),depthV128),14);

      // guard vertical offsets
      vert_lo = _mm_max_epi32(_mm_min_epi32(vert_lo,y_limit_max),y_limit_min);
      vert_hi = _mm_max_epi32(_mm_min_epi32(vert_hi,y_limit_max),y_limit_min);

      // 7-bit fractional part integer arithmetic

      // fractional part: for fine weighting
      const __m128i mask7F_32bit = _mm_set1_epi32(0x7F);
      __m128i horiz_lo_pre = horiz_lo;
      __m128i horiz_hi_pre = horiz_hi;
      __m128i vert_lo_pre = vert_lo;
      __m128i vert_hi_pre = vert_hi;
      if (SMAGL)
	  {
        // shift by 2; multiply by 4
        // FIX 180318 PF: slli instead of srli (when warp2).
        horiz_lo_pre = _mm_slli_epi32(horiz_lo_pre,SMAGL);
        horiz_hi_pre = _mm_slli_epi32(horiz_hi_pre,SMAGL);
        vert_lo_pre = _mm_slli_epi32(vert_lo_pre,SMAGL);
        vert_hi_pre = _mm_slli_epi32(vert_hi_pre,SMAGL);
      }
      __m128i horiz_weight = _mm_packs_epi32(_mm_and_si128(horiz_lo_pre, mask7F_32bit),_mm_and_si128(horiz_hi_pre, mask7F_32bit));
      __m128i vert_weight = _mm_packs_epi32(_mm_and_si128(vert_lo_pre, mask7F_32bit),_mm_and_si128(vert_hi_pre, mask7F_32bit));

      // integer part: the offset itself
      // FIX 180318 PF: No rounding. Same as C.
      horiz_lo = _mm_srai_epi32(horiz_lo,(7-SMAGL));
      horiz_hi = _mm_srai_epi32(horiz_hi,(7-SMAGL));
      __m128i horiz = _mm_packs_epi32(horiz_lo,horiz_hi); // signed 16 bits
      vert_lo = _mm_srai_epi32(vert_lo,7-SMAGL);
      vert_hi = _mm_srai_epi32(vert_hi,7-SMAGL);
      __m128i vert = _mm_packs_epi32(vert_lo,vert_hi);

      // horizontal things
      // add offset
      horiz = _mm_add_epi16(horiz,_mm_set1_epi16(x << SMAGL)); // still 16 bits
                                                         // guard horizontal offsets min/max
      __m128i horiz_offset = _mm_max_epi16(_mm_min_epi16(x_limit_max,horiz),x_limit_min);

      // mask out-of-screen offset weights
      horiz_weight = _mm_and_si128(horiz_weight,_mm_cmpgt_epi16(x_limit_max,horiz)); // mask out over max
      // FIX 180318 PF: change param order in andnot.
      horiz_weight = _mm_andnot_si128(_mm_cmpgt_epi16(x_limit_min,horiz),horiz_weight); // mask out below min

      // combine vertical and horizontal offset
      __m128i srcpitch_and_one = _mm_unpacklo_epi16(_mm_set1_epi16(src_pitch),_mm_set1_epi16(1));
      // const int32_t offs = (vert[i] * src_pitch) + (horiz_offset[i] * 1)     ?? + i; <- i offset later directly
      __m128i offs_lo = _mm_madd_epi16(_mm_unpacklo_epi16(vert,horiz_offset),srcpitch_and_one);
      __m128i offs_hi = _mm_madd_epi16(_mm_unpackhi_epi16(vert,horiz_offset),srcpitch_and_one);

      // read 2x8 pixels
      __m128i curr_01_lo = _mm_undefined_si128();
      __m128i curr_01_hi = _mm_undefined_si128();
      __m128i bottom_01_lo = _mm_undefined_si128();
      __m128i bottom_01_hi = _mm_undefined_si128();
      int offs;
      // lo
      // #0
      offs = _mm_cvtsi128_si32(offs_lo);
      offs_lo = _mm_srli_si128(offs_lo,4);

      // FIX 180318 PF: use *(uint32_t*)& everywhere (8x2 line)!.

      // stuff even and odd pixel pair, see later curr_0 and curr_1, bottom_0 and bottom_1
      curr_01_lo = _mm_insert_epi32(curr_01_lo,*(uint32_t *)&srcp[offs+0],0);
      bottom_01_lo = _mm_insert_epi32(bottom_01_lo,*(uint32_t *)&srcp2[offs+0],0);
      // #1
      offs = _mm_cvtsi128_si32(offs_lo);
      offs_lo = _mm_srli_si128(offs_lo,4);
      curr_01_lo = _mm_insert_epi32(curr_01_lo,*(uint32_t *)&srcp[offs+1*SMAG],1);
      bottom_01_lo = _mm_insert_epi32(bottom_01_lo,*(uint32_t *)&srcp2[offs+1*SMAG],1);
      // #2
      offs = _mm_cvtsi128_si32(offs_lo);
      offs_lo = _mm_srli_si128(offs_lo,4);
      curr_01_lo = _mm_insert_epi32(curr_01_lo,*(uint32_t *)&srcp[offs+2*SMAG],2);
      bottom_01_lo = _mm_insert_epi32(bottom_01_lo,*(uint32_t *)&srcp2[offs+2*SMAG],2);
      // #3
      offs = _mm_cvtsi128_si32(offs_lo);
      // not used anymore // offs_lo = _mm_srli_si128(offs_lo,4);
      curr_01_lo = _mm_insert_epi32(curr_01_lo,*(uint32_t *)&srcp[offs+3*SMAG],3);
      bottom_01_lo = _mm_insert_epi32(bottom_01_lo,*(uint32_t *)&srcp2[offs+3*SMAG],3);
      // high part, source offset is 4-7, target offset is 0-3 again
      // #4
      offs = _mm_cvtsi128_si32(offs_hi);
      offs_hi = _mm_srli_si128(offs_hi,4);
      curr_01_hi = _mm_insert_epi32(curr_01_hi,*(uint32_t *)&srcp[offs+4*SMAG],0);
      bottom_01_hi = _mm_insert_epi32(bottom_01_hi,*(uint32_t *)&srcp2[offs+4*SMAG],0);
      // #5
      offs = _mm_cvtsi128_si32(offs_hi);
      offs_hi = _mm_srli_si128(offs_hi,4);
      curr_01_hi = _mm_insert_epi32(curr_01_hi,*(uint32_t *)&srcp[offs+5*SMAG],1);
      bottom_01_hi = _mm_insert_epi32(bottom_01_hi,*(uint32_t *)&srcp2[offs+5*SMAG],1);
      // #6
      offs = _mm_cvtsi128_si32(offs_hi);
      offs_hi = _mm_srli_si128(offs_hi,4);
      curr_01_hi = _mm_insert_epi32(curr_01_hi,*(uint32_t *)&srcp[offs+6*SMAG],2);
      bottom_01_hi = _mm_insert_epi32(bottom_01_hi,*(uint32_t *)&srcp2[offs+6*SMAG],2);
      // #7
      offs = _mm_cvtsi128_si32(offs_hi);
      // not used anymore // offs_hi = _mm_srli_si128(offs_hi, 4);
      curr_01_hi = _mm_insert_epi32(curr_01_hi,*(uint32_t *)&srcp[offs+7*SMAG],3);
      bottom_01_hi = _mm_insert_epi32(bottom_01_hi,*(uint32_t *)&srcp2[offs+7*SMAG],3);

      // combine even and odds together
      __m128i mask0000FFFF = _mm_set1_epi32(0xFFFF);
      __m128i curr_0 = _mm_packus_epi32(_mm_and_si128(curr_01_lo,mask0000FFFF),_mm_and_si128(curr_01_hi,mask0000FFFF)); // evens
      __m128i curr_1 = _mm_packus_epi32(_mm_srli_epi32(curr_01_lo,16),_mm_srli_epi32(curr_01_hi,16)); // odds
      __m128i bottom_0 = _mm_packus_epi32(_mm_and_si128(bottom_01_lo,mask0000FFFF),_mm_and_si128(bottom_01_hi,mask0000FFFF)); // evens
      __m128i bottom_1 = _mm_packus_epi32(_mm_srli_epi32(bottom_01_lo,16),_mm_srli_epi32(bottom_01_hi,16)); // odds

      // calculate weighted averages of the four pixel groups
      // each pixel position has one vertical and one horizontal weight (0 to 127)
      __m128i one = _mm_set1_epi16(ARITH_ONE);
      __m128i rounder32bit = _mm_set1_epi32(ARITH_ROUNDER);
      __m128i shifter_to_signed = _mm_set1_epi16(-32768); // to allow signed mul for unsigned 16 bit

      // trick: convert to signed 16 bit (really this is not needed for 10-14 bits)
      if (!lessthan16bits)
      {
        curr_0 = _mm_sub_epi16(curr_0,shifter_to_signed);
        curr_1 = _mm_sub_epi16(curr_1,shifter_to_signed);
        bottom_0 = _mm_sub_epi16(bottom_0,shifter_to_signed);
        bottom_1 = _mm_sub_epi16(bottom_1,shifter_to_signed);
      }

      // curr = curr_0 * (1 - x0/128) + curr_1 * (x0/128)
      // bottom = bottom_0 * (1 - x0/128) + bottom_1 * (x0/128)
      __m128i inv_horiz_weight = _mm_sub_epi16(one,horiz_weight);
      
      __m128i curr_lo = _mm_madd_epi16(_mm_unpacklo_epi16(curr_0,curr_1),_mm_unpacklo_epi16(inv_horiz_weight,horiz_weight));
      __m128i curr_hi = _mm_madd_epi16(_mm_unpackhi_epi16(curr_0,curr_1),_mm_unpackhi_epi16(inv_horiz_weight,horiz_weight));
      curr_lo = _mm_srai_epi32(_mm_add_epi32(curr_lo,rounder32bit),ARITH_BITS);
      curr_hi = _mm_srai_epi32(_mm_add_epi32(curr_hi,rounder32bit),ARITH_BITS);
      // back to signed 16 bits
      __m128i curr = _mm_packs_epi32(curr_lo,curr_hi);

      __m128i bottom_lo = _mm_madd_epi16(_mm_unpacklo_epi16(bottom_0,bottom_1),_mm_unpacklo_epi16(inv_horiz_weight,horiz_weight));
      __m128i bottom_hi = _mm_madd_epi16(_mm_unpackhi_epi16(bottom_0,bottom_1),_mm_unpackhi_epi16(inv_horiz_weight,horiz_weight));
      bottom_lo = _mm_srai_epi32(_mm_add_epi32(bottom_lo,rounder32bit),ARITH_BITS);
      bottom_hi = _mm_srai_epi32(_mm_add_epi32(bottom_hi,rounder32bit),ARITH_BITS);
      // back to signed 16 bits
      __m128i bottom = _mm_packs_epi32(bottom_lo,bottom_hi);

      // result = curr * (1 - vert_weight/128) + bottom * (vert_weight/128)
      __m128i inv_vert_weight = _mm_sub_epi16(one,vert_weight);
      __m128i result_lo = _mm_madd_epi16(_mm_unpacklo_epi16(curr,bottom),_mm_unpacklo_epi16(inv_vert_weight,vert_weight));
      __m128i result_hi = _mm_madd_epi16(_mm_unpackhi_epi16(curr,bottom),_mm_unpackhi_epi16(inv_vert_weight,vert_weight));
      result_lo = _mm_srai_epi32(_mm_add_epi32(result_lo,rounder32bit),ARITH_BITS);
      result_hi = _mm_srai_epi32(_mm_add_epi32(result_hi,rounder32bit),ARITH_BITS);

      // combine clamp pixel min max

      // packs clamps -32768..32767 (0..65535 after going back to unsigned)
      __m128i result = _mm_packs_epi32(result_lo,result_hi);
      if (!lessthan16bits)
	  {
        // trick: convert to back to unsigned 16 bit (really this is not needed for 10-14 bits)
        result = _mm_add_epi16(result,shifter_to_signed);
      }
      if (lessthan16bits)
	  {
        // clamp to valid pixel range, not needed for exact 16 bit, since packs has done that
        result = _mm_min_epu16(result,pixel_max);
      }
      
      // for avs+ and 10-16bits pixels we can safely ignore range check, avs+ is guaranteed to have at least 32 bit alignment
      // we need here only align 16
      _mm_store_si128(reinterpret_cast<__m128i *>(dst+x),result);
      // if (x >= wmod8), store less bytes // not needed!

      // preload next 8 pixels
	  // prevent overread
	  if (x<lastx)
	  {
		edge_left = _mm_loadu_si128(reinterpret_cast<const __m128i *>(edgeptr+x+8-1));

		if ((x+8)<lastx)
		{
			edge_right = _mm_loadu_si128(reinterpret_cast<const __m128i *>(edgeptr+x+8+1));
		}
		else
		{
			edge_right = _mm_srli_si128(_mm_load_si128(reinterpret_cast<const __m128i *>(edgeptr+lastx)),2);
			edge_right = _mm_blendv_epi8(edge_right,_mm_set1_epi16(edgeptr[c]),mask_right);
		}
	  }
    }

    srcp += src_pitch*SMAG;
    srcp2 += src_pitch*SMAG;
    edgeptr += edge_pitch;
    dstp += dst_pitch;
  }
}


// this has to be called
// PF
static void warp0_u16(const unsigned char *srcp8,const unsigned char *edgep8,unsigned char *dstp8,const int32_t src_pitch_,
  const int32_t edge_pitch_,const int32_t dst_pitch_,const int32_t width,const int32_t height,int depth,int depthV,
  const uint8_t bits_per_sample)
{
  if (aWarpSharp_Enable_SSE41)
  {
    if (bits_per_sample<16)
      warp_u16_sse41_core<0,true>(srcp8,edgep8,dstp8,src_pitch_,edge_pitch_,dst_pitch_,width,height,depth,depthV,bits_per_sample);
    else
      warp_u16_sse41_core<0,false>(srcp8,edgep8,dstp8,src_pitch_,edge_pitch_,dst_pitch_,width,height,depth,depthV,bits_per_sample);
  }
  else
  {
    warp_c<0,uint16_t>(srcp8,edgep8,dstp8,src_pitch_,edge_pitch_,dst_pitch_,width,height,depth,depthV,bits_per_sample);
  }
}

// PF180313
static void warp2_u16(const unsigned char *srcp8,const unsigned char *edgep8,unsigned char *dstp8,const int32_t src_pitch_,
  const int32_t edge_pitch_,const int32_t dst_pitch_,const int32_t width,const int32_t height,int depth,int depthV,
  const uint8_t bits_per_sample)
{
  if (aWarpSharp_Enable_SSE41)
  {
    if (bits_per_sample<16)
      warp_u16_sse41_core<2,true>(srcp8,edgep8,dstp8,src_pitch_,edge_pitch_,dst_pitch_,width,height,depth,depthV,bits_per_sample);
    else
      warp_u16_sse41_core<2,false>(srcp8,edgep8,dstp8,src_pitch_,edge_pitch_,dst_pitch_,width,height,depth,depthV,bits_per_sample);
  }
  else
  {
    warp_c<2,uint16_t>(srcp8,edgep8,dstp8,src_pitch_,edge_pitch_,dst_pitch_,width,height,depth,depthV,bits_per_sample);
  }
}


// this has to be called
// PF
static void warp0_u16_MT(const unsigned char *srcp8,const unsigned char *edgep8,unsigned char *dstp8,const int32_t src_pitch_,
  const int32_t edge_pitch_,const int32_t dst_pitch_,const int32_t width,const int32_t height,int depth,int depthV,
  const uint8_t bits_per_sample,const int32_t ymin,const int32_t ymax)
{
  if (aWarpSharp_Enable_SSE41)
  {
    if (bits_per_sample<16)
      warp_u16_sse41_core_MT<0,true>(srcp8,edgep8,dstp8,src_pitch_,edge_pitch_,dst_pitch_,width,height,depth,depthV,bits_per_sample,
		ymin,ymax);
    else
      warp_u16_sse41_core_MT<0,false>(srcp8,edgep8,dstp8,src_pitch_,edge_pitch_,dst_pitch_,width,height,depth,depthV,bits_per_sample,
		ymin,ymax);
  }
  else
  {
    warp_c_MT<0,uint16_t>(srcp8,edgep8,dstp8,src_pitch_,edge_pitch_,dst_pitch_,width,height,depth,depthV,bits_per_sample,ymin,ymax);
  }
}


// PF180313
static void warp2_u16_MT(const unsigned char *srcp8,const unsigned char *edgep8,unsigned char *dstp8,const int32_t src_pitch_,
  const int32_t edge_pitch_,const int32_t dst_pitch_,const int32_t width,const int32_t height,int depth,int depthV,
  const uint8_t bits_per_sample,const int32_t ymin,const int32_t ymax)
{
  if (aWarpSharp_Enable_SSE41)
  {
    if (bits_per_sample<16)
      warp_u16_sse41_core_MT<2,true>(srcp8,edgep8,dstp8,src_pitch_,edge_pitch_,dst_pitch_,width,height,depth,depthV,bits_per_sample,
		ymin,ymax);
    else
      warp_u16_sse41_core_MT<2,false>(srcp8,edgep8,dstp8,src_pitch_,edge_pitch_,dst_pitch_,width,height,depth,depthV,bits_per_sample,
		ymin,ymax);
  }
  else
  {
    warp_c_MT<2,uint16_t>(srcp8,edgep8,dstp8,src_pitch_,edge_pitch_,dst_pitch_,width,height,depth,depthV,bits_per_sample,
		ymin,ymax);
  }
}


static void Warp0_8(const unsigned char *psrc,const unsigned char *pedg,unsigned char *pdst,const int32_t src_pitch,
	const int32_t edg_pitch,const int32_t dst_pitch,const int32_t dst_row_size,const int32_t dst_height,int32_t depthH,
	int32_t depthV)
{
	if ( (!aWarpSharp_Enable_SSE2) || (((reinterpret_cast<uintptr_t>(psrc) |
		reinterpret_cast<uintptr_t>(pedg) | reinterpret_cast<uintptr_t>(pdst)) & 15)!=0) ||
		(((src_pitch | edg_pitch | dst_pitch) & 15)!=0) ||
		(dst_height==1) || (src_pitch>32767) || (src_pitch<-32768) || (dst_row_size>32760) )
	{
		warp_c<0,uint8_t>(psrc,pedg,pdst,src_pitch,
			edg_pitch,dst_pitch,dst_row_size,dst_height,
			depthH,depthV,8);
		return;
	}

	const int32_t i = -((dst_row_size+3)&~3);
	const int32_t c = dst_row_size + i - 1;

	psrc -= i;
	pedg -= i;
	pdst -= i;

	depthH <<= 8;
	depthV <<= 8;

	const short x_limit_min[8] = {(short)i,(short)(i-1),(short)(i-2),(short)(i-3),(short)(i-4),(short)(i-5),(short)(i-6),
		(short)(i-7)};
	const short x_limit_max[8] = {(short)c,(short)(c-1),(short)(c-2),(short)(c-3),(short)(c-4),(short)(c-5),(short)(c-6),
		(short)(c-7)};

  if (aWarpSharp_Enable_AVX)
  {
    for (int32_t y=0; y<dst_height; y++)
    {
      int32_t y_limit_min = -y * 0x80;
      int32_t y_limit_max = (dst_height - y) * 0x80 - 0x81;
      int32_t edg_pitchp = -(y ? edg_pitch : 0);
      int32_t edg_pitchn = y != dst_height - 1 ? edg_pitch : 0;

	  JPSDR_Warp0_8_AVX(psrc,pedg,pdst,src_pitch,edg_pitchp,edg_pitchn,y_limit_min,y_limit_max,
		  x_limit_min,x_limit_max,i,depthH,depthV);

      psrc += src_pitch;
      pedg += edg_pitch;
      pdst += dst_pitch;
	}
  }
  else
  {
    for (int32_t y=0; y<dst_height; y++)
    {
      int32_t y_limit_min = -y * 0x80;
      int32_t y_limit_max = (dst_height - y) * 0x80 - 0x81;
      int32_t edg_pitchp = -(y ? edg_pitch : 0);
      int32_t edg_pitchn = y != dst_height - 1 ? edg_pitch : 0;

	  JPSDR_Warp0_8_SSE2(psrc,pedg,pdst,src_pitch,edg_pitchp,edg_pitchn,y_limit_min,y_limit_max,
		  x_limit_min,x_limit_max,i,depthH,depthV);

      psrc += src_pitch;
      pedg += edg_pitch;
      pdst += dst_pitch;
	}
  }
}


static void Warp0_8_MT(const unsigned char *psrc,const unsigned char *pedg,unsigned char *pdst,const int32_t src_pitch,
	const int32_t edg_pitch,const int32_t dst_pitch,const int32_t dst_row_size,const int32_t dst_height,int32_t depthH,
	int32_t depthV,const int32_t ymin,const int32_t ymax)
{
	if ( (!aWarpSharp_Enable_SSE2) || (((reinterpret_cast<uintptr_t>(psrc) |
		reinterpret_cast<uintptr_t>(pedg) | reinterpret_cast<uintptr_t>(pdst)) & 15)!=0) ||
		(((src_pitch | edg_pitch | dst_pitch) & 15)!=0) ||
		(src_pitch>32767) || (src_pitch<-32768) || (dst_row_size>32760) )
	{
		warp_c_MT<0,uint8_t>(psrc,pedg,pdst,src_pitch,
			edg_pitch,dst_pitch,dst_row_size,dst_height,
			depthH,depthV,8,ymin,ymax);
		return;
	}

	const int32_t i = -((dst_row_size+3)&~3);
	const int32_t c = dst_row_size + i - 1;

	psrc -= i;
	pedg -= i;
	pdst -= i;

	depthH <<= 8;
	depthV <<= 8;

	const short x_limit_min[8] = {(short)i,(short)(i-1),(short)(i-2),(short)(i-3),(short)(i-4),(short)(i-5),(short)(i-6),
		(short)(i-7)};
	const short x_limit_max[8] = {(short)c,(short)(c-1),(short)(c-2),(short)(c-3),(short)(c-4),(short)(c-5),(short)(c-6),
		(short)(c-7)};

  psrc += src_pitch*ymin;
  pedg += edg_pitch*ymin;
  pdst += dst_pitch*ymin;

  if (aWarpSharp_Enable_AVX)
  {
    for (int32_t y=ymin; y<ymax; y++)
    {
      int32_t y_limit_min = -y * 0x80;
      int32_t y_limit_max = (dst_height - y) * 0x80 - 0x81;
      int32_t edg_pitchp = -(y ? edg_pitch : 0);
      int32_t edg_pitchn = y != dst_height - 1 ? edg_pitch : 0;

	  JPSDR_Warp0_8_AVX(psrc,pedg,pdst,src_pitch,edg_pitchp,edg_pitchn,y_limit_min,y_limit_max,
		  x_limit_min,x_limit_max,i,depthH,depthV);

      psrc += src_pitch;
      pedg += edg_pitch;
      pdst += dst_pitch;
	}
  }
  else
  {
    for (int32_t y=ymin; y<ymax; y++)
    {
      int32_t y_limit_min = -y * 0x80;
      int32_t y_limit_max = (dst_height - y) * 0x80 - 0x81;
      int32_t edg_pitchp = -(y ? edg_pitch : 0);
      int32_t edg_pitchn = y != dst_height - 1 ? edg_pitch : 0;

	  JPSDR_Warp0_8_SSE2(psrc,pedg,pdst,src_pitch,edg_pitchp,edg_pitchn,y_limit_min,y_limit_max,
		  x_limit_min,x_limit_max,i,depthH,depthV);

      psrc += src_pitch;
      pedg += edg_pitch;
      pdst += dst_pitch;
	}
  }
}


static void Warp2_8(const unsigned char *psrc,const unsigned char *pedg,unsigned char *pdst,const int32_t src_pitch,
	const int32_t edg_pitch,const int32_t dst_pitch,const int32_t dst_row_size,const int32_t dst_height,int32_t depthH,
	int32_t depthV)
{
	if ( (!aWarpSharp_Enable_SSE2) || (((reinterpret_cast<uintptr_t>(psrc) |
		reinterpret_cast<uintptr_t>(pedg) | reinterpret_cast<uintptr_t>(pdst)) & 15)!=0) ||
		(((src_pitch | edg_pitch | dst_pitch) & 15)!=0) ||
		(dst_height==1) || (src_pitch>32767) || (src_pitch<-32768) || (dst_row_size>8184) )
	{
		warp_c<2,uint8_t>(psrc,pedg,pdst,src_pitch,
			edg_pitch,dst_pitch,dst_row_size,dst_height,
			depthH,depthV,8);
		return;
	}

	const int32_t i = -((dst_row_size+3)&~3);
	const int32_t c = dst_row_size + i - 1;
	const int32_t src_pitch4=src_pitch<<2;

	psrc -= (i << 2);
	pedg -= i;
	pdst -= i;

	depthH <<= 8;
	depthV <<= 8;

	const short x_limit_min[8] = {(short)(i<<2),(short)((i-1)<<2),(short)((i-2)<<2),(short)((i-3)<<2),(short)((i-4)<<2),
		(short)((i-5)<<2),(short)((i-6)<<2),(short)((i-7)<<2)};
	const short x_limit_max[8] = {(short)(c<<2),(short)((c-1)<<2),(short)((c-2)<<2),(short)((c-3)<<2),(short)((c-4)<<2),
		(short)((c-5)<<2),(short)((c-6)<<2),(short)((c-7)<<2)};

  if (aWarpSharp_Enable_AVX)
  {
    for (int32_t y=0; y<dst_height; y++)
    {
      int32_t y_limit_min = -y * 0x80;
      int32_t y_limit_max = (dst_height - y) * 0x80 - 0x81;
      int32_t edg_pitchp = -(y ? edg_pitch : 0);
      int32_t edg_pitchn = y != dst_height - 1 ? edg_pitch : 0;

	  JPSDR_Warp2_8_AVX(psrc,pedg,pdst,src_pitch,edg_pitchp,edg_pitchn,y_limit_min,y_limit_max,
		  x_limit_min,x_limit_max,i,depthH,depthV);

      psrc += src_pitch4;
      pedg += edg_pitch;
      pdst += dst_pitch;
	}
  }
  else
  {
    for (int32_t y=0; y<dst_height; y++)
    {
      int32_t y_limit_min = -y * 0x80;
      int32_t y_limit_max = (dst_height - y) * 0x80 - 0x81;
      int32_t edg_pitchp = -(y ? edg_pitch : 0);
      int32_t edg_pitchn = y != dst_height - 1 ? edg_pitch : 0;

	  JPSDR_Warp2_8_SSE2(psrc,pedg,pdst,src_pitch,edg_pitchp,edg_pitchn,y_limit_min,y_limit_max,
		  x_limit_min,x_limit_max,i,depthH,depthV);

      psrc += src_pitch4;
      pedg += edg_pitch;
      pdst += dst_pitch;
	}
  }
}


static void Warp2_8_MT(const unsigned char *psrc,const unsigned char *pedg,unsigned char *pdst,const int32_t src_pitch,
	const int32_t edg_pitch,const int32_t dst_pitch,const int32_t dst_row_size,const int32_t dst_height,int32_t depthH,
	int32_t depthV,const int32_t ymin,const int32_t ymax)
{
	if ( (!aWarpSharp_Enable_SSE2) || (((reinterpret_cast<uintptr_t>(psrc) |
		reinterpret_cast<uintptr_t>(pedg) | reinterpret_cast<uintptr_t>(pdst)) & 15)!=0) ||
		(((src_pitch | edg_pitch | dst_pitch) & 15)!=0) ||
		(src_pitch>32767) || (src_pitch<-32768) || (dst_row_size>8184) )
	{
		warp_c_MT<2,uint8_t>(psrc,pedg,pdst,src_pitch,
			edg_pitch,dst_pitch,dst_row_size,dst_height,
			depthH,depthV,8,ymin,ymax);
		return;
	}

	const int32_t i = -((dst_row_size+3)&~3);
	const int32_t c = dst_row_size + i - 1;
	const int32_t src_pitch4=src_pitch<<2;

	psrc -= (i << 2);
	pedg -= i;
	pdst -= i;

	depthH <<= 8;
	depthV <<= 8;

	const short x_limit_min[8] = {(short)(i<<2),(short)((i-1)<<2),(short)((i-2)<<2),(short)((i-3)<<2),(short)((i-4)<<2),
		(short)((i-5)<<2),(short)((i-6)<<2),(short)((i-7)<<2)};
	const short x_limit_max[8] = {(short)(c<<2),(short)((c-1)<<2),(short)((c-2)<<2),(short)((c-3)<<2),(short)((c-4)<<2),
		(short)((c-5)<<2),(short)((c-6)<<2),(short)((c-7)<<2)};

  psrc += src_pitch4*ymin;
  pedg += edg_pitch*ymin;
  pdst += dst_pitch*ymin;

  if (aWarpSharp_Enable_AVX)
  {
    for (int32_t y=ymin; y<ymax; y++)
    {
      int32_t y_limit_min = -y * 0x80;
      int32_t y_limit_max = (dst_height - y) * 0x80 - 0x81;
      int32_t edg_pitchp = -(y ? edg_pitch : 0);
      int32_t edg_pitchn = y != dst_height - 1 ? edg_pitch : 0;

	  JPSDR_Warp2_8_AVX(psrc,pedg,pdst,src_pitch,edg_pitchp,edg_pitchn,y_limit_min,y_limit_max,
		  x_limit_min,x_limit_max,i,depthH,depthV);

      psrc += src_pitch4;
      pedg += edg_pitch;
      pdst += dst_pitch;
	}
  }
  else
  {
    for (int32_t y=ymin; y<ymax; y++)
    {
      int32_t y_limit_min = -y * 0x80;
      int32_t y_limit_max = (dst_height - y) * 0x80 - 0x81;
      int32_t edg_pitchp = -(y ? edg_pitch : 0);
      int32_t edg_pitchn = y != dst_height - 1 ? edg_pitch : 0;

	  JPSDR_Warp2_8_SSE2(psrc,pedg,pdst,src_pitch,edg_pitchp,edg_pitchn,y_limit_min,y_limit_max,
		  x_limit_min,x_limit_max,i,depthH,depthV);

      psrc += src_pitch4;
      pedg += edg_pitch;
      pdst += dst_pitch;
	}
  }
}


// WxH min: 4x1, mul: 4x1
// thresh: 0..FFh
// dummy first and last result columns
static void Sobel_8(const unsigned char *psrc,unsigned char *pdst,const int32_t src_pitch, const int32_t dst_pitch,
	const int32_t src_height,const int32_t dst_row_size, int32_t thresh)
{
  const int32_t i = (dst_row_size + 3) >> 2;
  const int32_t ym2 = src_height-2;

  if (aWarpSharp_Enable_AVX)
  {
	JPSDR_Sobel_8_AVX_a(psrc,pdst,src_pitch,0,src_height,i,thresh);
	pdst[0] = pdst[1];
	pdst[dst_row_size-1] = pdst[dst_row_size-2];
	psrc += src_pitch;
	pdst += dst_pitch;

	JPSDR_Sobel_8_AVX_a(psrc,pdst,src_pitch,1,src_height,i,thresh);
	pdst[0] = pdst[1];
	pdst[dst_row_size-1] = pdst[dst_row_size-2];
	psrc += src_pitch;
	pdst += dst_pitch;

	for (int32_t y=2; y<ym2; y++)
    {
		JPSDR_Sobel_8_AVX(psrc,pdst,src_pitch,y,src_height,i,thresh);
		pdst[0] = pdst[1];
		pdst[dst_row_size-1] = pdst[dst_row_size-2];
		psrc += src_pitch;
		pdst += dst_pitch;
    }

	JPSDR_Sobel_8_AVX_b(psrc,pdst,src_pitch,ym2,src_height,i,thresh);
	pdst[0] = pdst[1];
	pdst[dst_row_size-1] = pdst[dst_row_size-2];
	psrc += src_pitch;
	pdst += dst_pitch;

	JPSDR_Sobel_8_AVX_b(psrc,pdst,src_pitch,ym2+1,src_height,i,thresh);
	pdst[0] = pdst[1];
	pdst[dst_row_size-1] = pdst[dst_row_size-2];
  }
  else
  {
	JPSDR_Sobel_8_SSE2_a(psrc,pdst,src_pitch,0,src_height,i,thresh);
	pdst[0] = pdst[1];
	pdst[dst_row_size-1] = pdst[dst_row_size-2];
	psrc += src_pitch;
	pdst += dst_pitch;

	JPSDR_Sobel_8_SSE2_a(psrc,pdst,src_pitch,1,src_height,i,thresh);
	pdst[0] = pdst[1];
	pdst[dst_row_size-1] = pdst[dst_row_size-2];
	psrc += src_pitch;
	pdst += dst_pitch;

	for (int32_t y=2; y<ym2; y++)
    {
		JPSDR_Sobel_8_SSE2(psrc,pdst,src_pitch,y,src_height,i,thresh);
		pdst[0] = pdst[1];
		pdst[dst_row_size-1] = pdst[dst_row_size-2];
		psrc += src_pitch;
		pdst += dst_pitch;
    }

	JPSDR_Sobel_8_SSE2_b(psrc,pdst,src_pitch,ym2,src_height,i,thresh);
	pdst[0] = pdst[1];
	pdst[dst_row_size-1] = pdst[dst_row_size-2];
	psrc += src_pitch;
	pdst += dst_pitch;

	JPSDR_Sobel_8_SSE2_b(psrc,pdst,src_pitch,ym2+1,src_height,i,thresh);
	pdst[0] = pdst[1];
	pdst[dst_row_size-1] = pdst[dst_row_size-2];
  }
}


static void Sobel_16(const unsigned char *psrc,unsigned char *pdst,const int32_t src_pitch, const int32_t dst_pitch,
	const int32_t src_height,int32_t dst_row_size, int32_t thresh,uint8_t bit_pixel)
{
  const int32_t i = (dst_row_size + 3) >> 2;
  const int32_t ym2 = src_height-2;
  uint16_t *dst;

  dst_row_size >>= 1;
  thresh <<= (bit_pixel-8);

  if (aWarpSharp_Enable_AVX)
  {
	dst=(uint16_t *)pdst;
    JPSDR_Sobel_16_AVX_a(psrc,pdst,src_pitch,0,src_height,i,thresh);
	dst[0]=dst[1];
	dst[dst_row_size-1]=dst[dst_row_size-2];
	psrc += src_pitch;
	pdst += dst_pitch;

	dst=(uint16_t *)pdst;
    JPSDR_Sobel_16_AVX_a(psrc,pdst,src_pitch,1,src_height,i,thresh);
	dst[0]=dst[1];
	dst[dst_row_size-1]=dst[dst_row_size-2];
	psrc += src_pitch;
	pdst += dst_pitch;

    for (int32_t y=2; y<ym2; y++)
    {
		dst=(uint16_t *)pdst;

		JPSDR_Sobel_16_AVX(psrc,pdst,src_pitch,y,src_height,i,thresh);
		dst[0]=dst[1];
		dst[dst_row_size-1]=dst[dst_row_size-2];

		psrc += src_pitch;
		pdst += dst_pitch;
    }

	dst=(uint16_t *)pdst;
    JPSDR_Sobel_16_AVX_b(psrc,pdst,src_pitch,ym2,src_height,i,thresh);
	dst[0]=dst[1];
	dst[dst_row_size-1]=dst[dst_row_size-2];
	psrc += src_pitch;
	pdst += dst_pitch;

	dst=(uint16_t *)pdst;
    JPSDR_Sobel_16_AVX_b(psrc,pdst,src_pitch,ym2+1,src_height,i,thresh);
	dst[0]=dst[1];
	dst[dst_row_size-1]=dst[dst_row_size-2];
  }
  else
  {
    dst=(uint16_t *)pdst;
	JPSDR_Sobel_16_SSE2_a(psrc,pdst,src_pitch,0,src_height,i,thresh);
	dst[0]=dst[1];
	dst[dst_row_size-1]=dst[dst_row_size-2];
	psrc += src_pitch;
	pdst += dst_pitch;

    dst=(uint16_t *)pdst;
	JPSDR_Sobel_16_SSE2_a(psrc,pdst,src_pitch,1,src_height,i,thresh);
	dst[0]=dst[1];
	dst[dst_row_size-1]=dst[dst_row_size-2];
	psrc += src_pitch;
	pdst += dst_pitch;

    for (int32_t y=2; y<ym2; y++)
    {
		dst=(uint16_t *)pdst;

		JPSDR_Sobel_16_SSE2(psrc,pdst,src_pitch,y,src_height,i,thresh);
		dst[0]=dst[1];
		dst[dst_row_size-1]=dst[dst_row_size-2];

		psrc += src_pitch;
		pdst += dst_pitch;
    }

    dst=(uint16_t *)pdst;
	JPSDR_Sobel_16_SSE2_b(psrc,pdst,src_pitch,ym2,src_height,i,thresh);
	dst[0]=dst[1];
	dst[dst_row_size-1]=dst[dst_row_size-2];
	psrc += src_pitch;
	pdst += dst_pitch;

    dst=(uint16_t *)pdst;
	JPSDR_Sobel_16_SSE2_b(psrc,pdst,src_pitch,ym2+1,src_height,i,thresh);
	dst[0]=dst[1];
	dst[dst_row_size-1]=dst[dst_row_size-2];
  }
}


static void Sobel_8_MT(const unsigned char *psrc,unsigned char *pdst,const int32_t src_pitch, const int32_t dst_pitch,
	const int32_t src_height,const int32_t dst_row_size, int32_t thresh,const int32_t ymin,const int32_t ymax,
	const bool top,const bool bottom)
{
  const int32_t i = (dst_row_size + 3) >> 2;
  const int32_t ymin0 = (top)?ymin+2:ymin;
  const int32_t ymax0 = (bottom)?ymax-2:ymax;

  psrc += src_pitch*ymin;
  pdst += dst_pitch*ymin;

  if (aWarpSharp_Enable_AVX)
  {
    if (top)
	{
		JPSDR_Sobel_8_AVX_a(psrc,pdst,src_pitch,ymin,src_height,i,thresh);
		pdst[0] = pdst[1];
		pdst[dst_row_size-1] = pdst[dst_row_size-2];
		psrc += src_pitch;
		pdst += dst_pitch;

		JPSDR_Sobel_8_AVX_a(psrc,pdst,src_pitch,ymin+1,src_height,i,thresh);
		pdst[0] = pdst[1];
		pdst[dst_row_size-1] = pdst[dst_row_size-2];
		psrc += src_pitch;
		pdst += dst_pitch;
	}
    for (int32_t y=ymin0; y<ymax0; y++)
    {
		JPSDR_Sobel_8_AVX(psrc,pdst,src_pitch,y,src_height,i,thresh);
		pdst[0] = pdst[1];
		pdst[dst_row_size-1] = pdst[dst_row_size-2];
		psrc += src_pitch;
		pdst += dst_pitch;
    }
	if (bottom)
	{
		JPSDR_Sobel_8_AVX_b(psrc,pdst,src_pitch,ymax0,src_height,i,thresh);
		pdst[0] = pdst[1];
		pdst[dst_row_size-1] = pdst[dst_row_size-2];		
		psrc += src_pitch;
		pdst += dst_pitch;

		JPSDR_Sobel_8_AVX_b(psrc,pdst,src_pitch,ymax0+1,src_height,i,thresh);
		pdst[0] = pdst[1];
		pdst[dst_row_size-1] = pdst[dst_row_size-2];		
	}
  }
  else
  {
    if (top)
	{
		JPSDR_Sobel_8_SSE2_a(psrc,pdst,src_pitch,ymin,src_height,i,thresh);
		pdst[0] = pdst[1];
		pdst[dst_row_size-1] = pdst[dst_row_size-2];
		psrc += src_pitch;
		pdst += dst_pitch;	

		JPSDR_Sobel_8_SSE2_a(psrc,pdst,src_pitch,ymin+1,src_height,i,thresh);
		pdst[0] = pdst[1];
		pdst[dst_row_size-1] = pdst[dst_row_size-2];
		psrc += src_pitch;
		pdst += dst_pitch;		
	}
    for (int32_t y=ymin0; y<ymax0; y++)
    {
		JPSDR_Sobel_8_SSE2(psrc,pdst,src_pitch,y,src_height,i,thresh);
		pdst[0] = pdst[1];
		pdst[dst_row_size-1] = pdst[dst_row_size-2];
		psrc += src_pitch;
		pdst += dst_pitch;
    }
    if (bottom)
	{
		JPSDR_Sobel_8_SSE2_b(psrc,pdst,src_pitch,ymax0,src_height,i,thresh);
		pdst[0] = pdst[1];
		pdst[dst_row_size-1] = pdst[dst_row_size-2];
		psrc += src_pitch;
		pdst += dst_pitch;

		JPSDR_Sobel_8_SSE2_b(psrc,pdst,src_pitch,ymax0+1,src_height,i,thresh);
		pdst[0] = pdst[1];
		pdst[dst_row_size-1] = pdst[dst_row_size-2];
	}
  }
}


static void Sobel_16_MT(const unsigned char *psrc,unsigned char *pdst,const int32_t src_pitch, const int32_t dst_pitch,
	const int32_t src_height,int32_t dst_row_size, int32_t thresh,uint8_t bit_pixel,const int32_t ymin,const int32_t ymax,
	const bool top,const bool bottom)
{
  const int32_t i = (dst_row_size + 3) >> 2;
  const int32_t ymin0 = (top)?ymin+2:ymin;
  const int32_t ymax0 = (bottom)?ymax-2:ymax;
  uint16_t *dst;

  dst_row_size >>= 1;
  thresh <<= (bit_pixel-8);
  psrc += src_pitch*ymin;
  pdst += dst_pitch*ymin;

  if (aWarpSharp_Enable_AVX)
  {
    if (top)
	{
		dst=(uint16_t *)pdst;
		JPSDR_Sobel_16_AVX_a(psrc,pdst,src_pitch,ymin,src_height,i,thresh);
		dst[0]=dst[1];
		dst[dst_row_size-1]=dst[dst_row_size-2];
		psrc += src_pitch;
		pdst += dst_pitch;

		dst=(uint16_t *)pdst;
		JPSDR_Sobel_16_AVX_a(psrc,pdst,src_pitch,ymin+1,src_height,i,thresh);
		dst[0]=dst[1];
		dst[dst_row_size-1]=dst[dst_row_size-2];
		psrc += src_pitch;
		pdst += dst_pitch;
	}
    for (int32_t y=ymin0; y<ymax0; y++)
    {
		dst=(uint16_t *)pdst;

		JPSDR_Sobel_16_AVX(psrc,pdst,src_pitch,y,src_height,i,thresh);
		dst[0]=dst[1];
		dst[dst_row_size-1]=dst[dst_row_size-2];

		psrc += src_pitch;
		pdst += dst_pitch;
    }
    if (bottom)
	{
		dst=(uint16_t *)pdst;
		JPSDR_Sobel_16_AVX_b(psrc,pdst,src_pitch,ymax0,src_height,i,thresh);
		dst[0]=dst[1];
		dst[dst_row_size-1]=dst[dst_row_size-2];
		psrc += src_pitch;
		pdst += dst_pitch;

		dst=(uint16_t *)pdst;
		JPSDR_Sobel_16_AVX_b(psrc,pdst,src_pitch,ymax0+1,src_height,i,thresh);
		dst[0]=dst[1];
		dst[dst_row_size-1]=dst[dst_row_size-2];
	}
  }
  else
  {
    if (top)
	{
		dst=(uint16_t *)pdst;
		JPSDR_Sobel_16_SSE2_a(psrc,pdst,src_pitch,ymin,src_height,i,thresh);
		dst[0]=dst[1];
		dst[dst_row_size-1]=dst[dst_row_size-2];
		psrc += src_pitch;
		pdst += dst_pitch;

		dst=(uint16_t *)pdst;
		JPSDR_Sobel_16_SSE2_a(psrc,pdst,src_pitch,ymin+1,src_height,i,thresh);
		dst[0]=dst[1];
		dst[dst_row_size-1]=dst[dst_row_size-2];
		psrc += src_pitch;
		pdst += dst_pitch;
	}
    for (int32_t y=ymin0; y<ymax0; y++)
    {
		dst=(uint16_t *)pdst;

		JPSDR_Sobel_16_SSE2(psrc,pdst,src_pitch,y,src_height,i,thresh);
		dst[0]=dst[1];
		dst[dst_row_size-1]=dst[dst_row_size-2];

		psrc += src_pitch;
		pdst += dst_pitch;
    }
    if (bottom)
	{
		dst=(uint16_t *)pdst;
		JPSDR_Sobel_16_SSE2_b(psrc,pdst,src_pitch,ymax0,src_height,i,thresh);
		dst[0]=dst[1];
		dst[dst_row_size-1]=dst[dst_row_size-2];
		psrc += src_pitch;
		pdst += dst_pitch;

		dst=(uint16_t *)pdst;
		JPSDR_Sobel_16_SSE2_b(psrc,pdst,src_pitch,ymax0+1,src_height,i,thresh);
		dst[0]=dst[1];
		dst[dst_row_size-1]=dst[dst_row_size-2];
	}
  }
}


static AVS_FORCEINLINE uint8_t BlurR6_Pixel_8(const uint8_t *psrc,const int32_t x,const int32_t width)
{
    const int32_t wm1=width-1;

    const int32_t a1=avg(psrc[max(0,x-1)],psrc[min(wm1,x+1)]);
    const int32_t a2=avg(psrc[max(0,x-2)],psrc[min(wm1,x+2)]);
    const int32_t a3=avg(psrc[max(0,x-3)],psrc[min(wm1,x+3)]);
    const int32_t a4=avg(psrc[max(0,x-4)],psrc[min(wm1,x+4)]);
    const int32_t a5=avg(psrc[max(0,x-5)],psrc[min(wm1,x+5)]);
    const int32_t a6=avg(psrc[max(0,x-6)],psrc[min(wm1,x+6)]);

    const int32_t b1=avg(avg(a2,a1),psrc[x]);
    const int32_t b2=avg(avg(a6,a5),avg(a4,a3));

    return(static_cast<uint8_t>(avg(avg(b2,b1),b1)));
}

// WxH min: 1x12, mul: 1x1 (write 16x1)
// (6+5+4+3)/16 + (2+1)*3/16 + (0)*6/16
static void BlurR6_8(unsigned char *const psrc,unsigned char *const ptmp,const int32_t src_pitch,const int32_t tmp_pitch,
	const int32_t src_height,const int32_t src_row_size,bool processH,bool processV)
{
  unsigned char *psrc2,*ptmp2;
  const int32_t src_row_size_16 = (src_row_size + 15) >> 4;

  psrc2 = psrc;
  ptmp2 = ptmp;

  // Horizontal Blur
  // WxH min: 1x1, mul: 1x1 (write 16x1)
  if (processH)
  {
	  if (aWarpSharp_Enable_AVX)
	  {
	    for (int32_t y=0; y<src_height; y++)
		{
			JPSDR_H_BlurR6_8_AVX(psrc2,ptmp2,src_row_size,dq0toF);
			psrc2 += src_pitch;
			ptmp2 += tmp_pitch;
		}
	  }
	else
	{
		const int32_t left=min(6,src_row_size);
		const int32_t src_row_size_16w=max(0,src_row_size-12)>>4;
		const int32_t right=left+(src_row_size_16w<<4);

		for (int32_t y=0; y<src_height; y++)
		{
			for (int32_t x=0; x<left; x++)
				ptmp2[x]=BlurR6_Pixel_8(psrc2,x,src_row_size);

			if (src_row_size_16w>0)
				JPSDR_H_BlurR6_8_SSE2(psrc2+6,ptmp2+6,src_row_size_16w);

			for (int32_t x=right; x<src_row_size; x++)
				ptmp2[x]=BlurR6_Pixel_8(psrc2,x,src_row_size);

			psrc2+=src_pitch;
			ptmp2+=tmp_pitch;
		}
	  }
  }
  else
  {
	  for (int32_t y=0; y<src_height; y++)
	  {
		  memcpy(ptmp2,psrc2,src_row_size);
		  psrc2 += src_pitch;
		  ptmp2 += tmp_pitch;
	  }
  }

  // Vertical Blur
  // WxH min: 1x12, mul: 1x1 (write 16x1)
  psrc2 = psrc;
  ptmp2 = ptmp;

  if (processV)
  {
    int32_t y;
	const int32_t height_6=src_height-6;

	  if (aWarpSharp_Enable_AVX)
	  {
    for (y=0; y<6; y++)
    {
		JPSDR_V_BlurR6a_8_AVX(psrc2,ptmp2,tmp_pitch,src_row_size_16);
		psrc2 += src_pitch;
		ptmp2 += tmp_pitch;
    }

	ptmp2 = ptmp;
    for (; y<height_6; y++)
    {
		JPSDR_V_BlurR6b_8_AVX(psrc2,ptmp2,tmp_pitch,src_row_size_16);
		psrc2 += src_pitch;
		ptmp2 += tmp_pitch;
    }

    for (; y<src_height; y++)
    {
		JPSDR_V_BlurR6c_8_AVX(psrc2,ptmp2,tmp_pitch,src_row_size_16);
		psrc2 += src_pitch;
		ptmp2 += tmp_pitch;
    }

	  }
	  else
	  {
    // SSE2 version
    for (y=0; y<6; y++)
    {
		JPSDR_V_BlurR6a_8_SSE2(psrc2,ptmp2,tmp_pitch,src_row_size_16);
		psrc2 += src_pitch;
		ptmp2 += tmp_pitch;
    }

	ptmp2 = ptmp;
    for (; y<height_6; y++)
    {
		JPSDR_V_BlurR6b_8_SSE2(psrc2,ptmp2,tmp_pitch,src_row_size_16);
		psrc2 += src_pitch;
		ptmp2 += tmp_pitch;
    }

    for (; y<src_height; y++)
    {
		JPSDR_V_BlurR6c_8_SSE2(psrc2,ptmp2,tmp_pitch,src_row_size_16);
		psrc2 += src_pitch;
		ptmp2 += tmp_pitch;
    }

	  }
  }
  else
  {
	  for (int32_t y=0; y<src_height; y++)
	  {
		  memcpy(psrc2,ptmp2,src_row_size);
		  psrc2 += src_pitch;
		  ptmp2 += tmp_pitch;
	  }
  }

}


// WxH min: 1x12, mul: 1x1 (write 16x1)
// (6+5+4+3)/16 + (2+1)*3/16 + (0)*6/16
static void BlurR6_16(unsigned char *const psrc,unsigned char *const ptmp,const int32_t src_pitch,const int32_t tmp_pitch,
	const int32_t src_height,const int32_t src_row_size,bool processH,bool processV)
{
  const int32_t src_row_size_16 = (src_row_size + 15) >> 4;
  unsigned char *psrc2,*ptmp2;

  psrc2 = psrc;
  ptmp2 = ptmp;

  // Horizontal Blur
  // WxH min: 1x1, mul: 1x1 (write 16x1)
  if (processH)
  {
  		const int32_t offsetw1=src_row_size-16-12,offsetw2=src_row_size-16;
		int32_t src_row_size_16w = (src_row_size-24 + 15) >> 4;
		const bool testw=(24+(src_row_size_16w << 4))>abs(src_pitch)?true:false;
		if (testw) src_row_size_16w--;

	  if (aWarpSharp_Enable_AVX)
	  {
		for (int32_t y=0; y<src_height; y++)
		{
			JPSDR_H_BlurR6a_16_AVX(psrc2,ptmp2);
			JPSDR_H_BlurR6_16_AVX(psrc2+12,ptmp2+12,src_row_size_16w);
			if (testw) JPSDR_H_BlurR6b_16_AVX(psrc2+offsetw1,ptmp2+offsetw1);
			JPSDR_H_BlurR6c_16_AVX(psrc2+offsetw2,ptmp2+offsetw2);

			psrc2 += src_pitch;
			ptmp2 += tmp_pitch;
		}
	  }
	  else
	  {
		// SSE2 version
		for (int32_t y=0; y<src_height; y++)
		{
			JPSDR_H_BlurR6a_16_SSE2(psrc2,ptmp2);
			JPSDR_H_BlurR6_16_SSE2(psrc2+12,ptmp2+12,src_row_size_16w);
			if (testw) JPSDR_H_BlurR6b_16_SSE2(psrc2+offsetw1,ptmp2+offsetw1);
			JPSDR_H_BlurR6c_16_SSE2(psrc2+offsetw2,ptmp2+offsetw2);
			
			psrc2 += src_pitch;
			ptmp2 += tmp_pitch;
		}
	  }
  }
  else
  {
	  for (int32_t y=0; y<src_height; y++)
	  {
		  memcpy(ptmp2,psrc2,src_row_size);
		  psrc2 += src_pitch;
		  ptmp2 += tmp_pitch;
	  }
  }

  // Vertical Blur
  // WxH min: 1x12, mul: 1x1 (write 16x1)
  psrc2 = psrc;
  ptmp2 = ptmp;

  if (processV)
  {
    int32_t y;
	const int32_t height_6=src_height-6;

	  if (aWarpSharp_Enable_AVX)
	  {
    for (y=0; y<6; y++)
    {
		JPSDR_V_BlurR6a_16_AVX(psrc2,ptmp2,tmp_pitch,src_row_size_16);
		psrc2 += src_pitch;
		ptmp2 += tmp_pitch;
    }

	ptmp2 = ptmp;
    for (; y<height_6; y++)
    {
		JPSDR_V_BlurR6b_16_AVX(psrc2,ptmp2,tmp_pitch,src_row_size_16);
		psrc2 += src_pitch;
		ptmp2 += tmp_pitch;
    }

    for (; y<src_height; y++)
    {
		JPSDR_V_BlurR6c_16_AVX(psrc2,ptmp2,tmp_pitch,src_row_size_16);
		psrc2 += src_pitch;
		ptmp2 += tmp_pitch;
    }
	  }
	  else
	  {
    // SSE2 version
    for (y=0; y<6; y++)
    {
		JPSDR_V_BlurR6a_16_SSE2(psrc2,ptmp2,tmp_pitch,src_row_size_16);
		psrc2 += src_pitch;
		ptmp2 += tmp_pitch;
    }

	ptmp2 = ptmp;
    for (; y<height_6; y++)
    {
		JPSDR_V_BlurR6b_16_SSE2(psrc2,ptmp2,tmp_pitch,src_row_size_16);
		psrc2 += src_pitch;
		ptmp2 += tmp_pitch;
    }

    for (; y<src_height; y++)
    {
		JPSDR_V_BlurR6c_16_SSE2(psrc2,ptmp2,tmp_pitch,src_row_size_16);
		psrc2 += src_pitch;
		ptmp2 += tmp_pitch;
    }

	  }
  }
  else
  {
	  for (int32_t y=0; y<src_height; y++)
	  {
		  memcpy(psrc2,ptmp2,src_row_size);
		  psrc2 += src_pitch;
		  ptmp2 += tmp_pitch;
	  }
  }
}


static void BlurR6_8_MT_H(unsigned char *const psrc,unsigned char *const ptmp,const int32_t src_pitch,const int32_t tmp_pitch,
	const int32_t src_height,const int32_t src_row_size,bool process,const int32_t ymin,const int32_t ymax)
{
  unsigned char *psrc2,*ptmp2;

  psrc2 = psrc+ymin*src_pitch;
  ptmp2 = ptmp+ymin*tmp_pitch;

  // Horizontal Blur
  // WxH min: 1x1, mul: 1x1 (write 16x1)
  if (process)
  {
	  if (aWarpSharp_Enable_AVX)
	  {
	    for (int32_t y=ymin; y<ymax; y++)
		{
			JPSDR_H_BlurR6_8_AVX(psrc2,ptmp2,src_row_size,dq0toF);
			psrc2 += src_pitch;
			ptmp2 += tmp_pitch;
		}
	  }
	else
	{
		const int32_t left=min(6,src_row_size);
		const int32_t src_row_size_16w=max(0,src_row_size-12)>>4;
		const int32_t right=left+(src_row_size_16w<<4);

		for (int32_t y=ymin; y<ymax; y++)
		{
			for (int32_t x=0; x<left; x++)
				ptmp2[x]=BlurR6_Pixel_8(psrc2,x,src_row_size);

			if (src_row_size_16w>0)
				JPSDR_H_BlurR6_8_SSE2(psrc2+6,ptmp2+6,src_row_size_16w);

			for (int32_t x=right; x<src_row_size; x++)
				ptmp2[x]=BlurR6_Pixel_8(psrc2,x,src_row_size);

			psrc2+=src_pitch;
			ptmp2+=tmp_pitch;
		}
	}
  }
  else
  {
	  for (int32_t y=ymin; y<ymax; y++)
	  {
		  memcpy(ptmp2,psrc2,src_row_size);
		  psrc2 += src_pitch;
		  ptmp2 += tmp_pitch;
	  }
  }
}


static void BlurR6_16_MT_H(unsigned char *const psrc,unsigned char *const ptmp,const int32_t src_pitch,const int32_t tmp_pitch,
	const int32_t src_height,const int32_t src_row_size,bool process,const int32_t ymin,const int32_t ymax)
{
  unsigned char *psrc2,*ptmp2;

  psrc2 = psrc+ymin*src_pitch;
  ptmp2 = ptmp+ymin*tmp_pitch;

  // Horizontal Blur
  // WxH min: 1x1, mul: 1x1 (write 16x1)
  if (process)
  {
  		const int32_t offsetw1=src_row_size-16-12,offsetw2=src_row_size-16;
		int32_t src_row_size_16w = (src_row_size-24 + 15) >> 4;
		const bool testw=(24+(src_row_size_16w << 4))>abs(src_pitch)?true:false;
		if (testw) src_row_size_16w--;

	  if (aWarpSharp_Enable_AVX)
	  {
		for (int32_t y=ymin; y<ymax; y++)
		{
			JPSDR_H_BlurR6a_16_AVX(psrc2,ptmp2);
			JPSDR_H_BlurR6_16_AVX(psrc2+12,ptmp2+12,src_row_size_16w);
			if (testw) JPSDR_H_BlurR6b_16_AVX(psrc2+offsetw1,ptmp2+offsetw1);
			JPSDR_H_BlurR6c_16_AVX(psrc2+offsetw2,ptmp2+offsetw2);

			psrc2 += src_pitch;
			ptmp2 += tmp_pitch;
		}
	  }
	  else
	  {
		// SSE2 version
		for (int32_t y=ymin; y<ymax; y++)
		{
			JPSDR_H_BlurR6a_16_SSE2(psrc2,ptmp2);
			JPSDR_H_BlurR6_16_SSE2(psrc2+12,ptmp2+12,src_row_size_16w);
			if (testw) JPSDR_H_BlurR6b_16_SSE2(psrc2+offsetw1,ptmp2+offsetw1);
			JPSDR_H_BlurR6c_16_SSE2(psrc2+offsetw2,ptmp2+offsetw2);

			psrc2 += src_pitch;
			ptmp2 += tmp_pitch;
		}
	  }
  }
  else
  {
	  for (int32_t y=ymin; y<ymax; y++)
	  {
		  memcpy(ptmp2,psrc2,src_row_size);
		  psrc2 += src_pitch;
		  ptmp2 += tmp_pitch;
	  }
  }
}


static void BlurR6_8_MT_V(unsigned char *const psrc,unsigned char *const ptmp,const int32_t src_pitch,const int32_t tmp_pitch,
	const int32_t src_height,const int32_t src_row_size,bool process,const int32_t ymin,const int32_t ymax)
{
  const int32_t src_row_size_16 = (src_row_size + 15) >> 4;
  unsigned char *psrc2,*ptmp2;
   
  // Vertical Blur
  // WxH min: 1x12, mul: 1x1 (write 16x1)
  psrc2 = psrc+ymin*src_pitch;

  if (process)
  {
    int32_t y;
	const int32_t height_6=src_height-6;

	  if (aWarpSharp_Enable_AVX)
	  {
	if (ymin<6)
	{
		const int32_t ymax0=min(6,ymax);

		ptmp2 = ptmp+ymin*tmp_pitch;

	    for (y=ymin; y<ymax0; y++)
		{
			JPSDR_V_BlurR6a_8_AVX(psrc2,ptmp2,tmp_pitch,src_row_size_16);
			psrc2 += src_pitch;
			ptmp2 += tmp_pitch;
		}
	}
	else y=ymin;

	if (ymax>6)
	{
		const int32_t ymax0=min(height_6,ymax);

		ptmp2 = ptmp+(y-6)*tmp_pitch;

		if (y<height_6)
		{
			for (; y<ymax0; y++)
			{
				JPSDR_V_BlurR6b_8_AVX(psrc2,ptmp2,tmp_pitch,src_row_size_16);
				psrc2 += src_pitch;
				ptmp2 += tmp_pitch;
			}
		}

		if (ymax>height_6)
		{
			for (; y<ymax; y++)
			{
				JPSDR_V_BlurR6c_8_AVX(psrc2,ptmp2,tmp_pitch,src_row_size_16);
				psrc2 += src_pitch;
				ptmp2 += tmp_pitch;
			}
		}
	}
	  }
	  else
	  {
    // SSE2 version
	if (ymin<6)
	{
		const int32_t ymax0=min(6,ymax);

		ptmp2 = ptmp+ymin*tmp_pitch;

	    for (y=ymin; y<ymax0; y++)
		{
			JPSDR_V_BlurR6a_8_SSE2(psrc2,ptmp2,tmp_pitch,src_row_size_16);
			psrc2 += src_pitch;
			ptmp2 += tmp_pitch;
		}
	}
	else y=ymin;

	if (ymax>6)
	{
		const int32_t ymax0=min(height_6,ymax);

		ptmp2 = ptmp+(y-6)*tmp_pitch;

		if (y<height_6)
		{
			for (; y<ymax0; y++)
			{
				JPSDR_V_BlurR6b_8_SSE2(psrc2,ptmp2,tmp_pitch,src_row_size_16);
				psrc2 += src_pitch;
				ptmp2 += tmp_pitch;
			}
		}

		if (ymax>height_6)
		{
			for (; y<ymax; y++)
			{
				JPSDR_V_BlurR6c_8_SSE2(psrc2,ptmp2,tmp_pitch,src_row_size_16);
				psrc2 += src_pitch;
				ptmp2 += tmp_pitch;
			}
		}
	}

	  }
  }
  else
  {
	  ptmp2 = ptmp+ymin*tmp_pitch;

	  for (int32_t y=ymin; y<ymax; y++)
	  {
		  memcpy(psrc2,ptmp2,src_row_size);
		  psrc2 += src_pitch;
		  ptmp2 += tmp_pitch;
	  }
  }

}


static void BlurR6_16_MT_V(unsigned char *const psrc,unsigned char *const ptmp,const int32_t src_pitch,const int32_t tmp_pitch,
	const int32_t src_height,const int32_t src_row_size,bool process,const int32_t ymin,const int32_t ymax)
{
  const int32_t src_row_size_16 = (src_row_size + 15) >> 4;
  unsigned char *psrc2,*ptmp2;
   
  // Vertical Blur
  // WxH min: 1x12, mul: 1x1 (write 16x1)
  psrc2 = psrc+ymin*src_pitch;

  if (process)
  {
    int32_t y;
	const int32_t height_6=src_height-6;

	  if (aWarpSharp_Enable_AVX)
	  {
	if (ymin<6)
	{
		const int32_t ymax0=min(6,ymax);

		ptmp2 = ptmp+ymin*tmp_pitch;

	    for (y=ymin; y<ymax0; y++)
		{
			JPSDR_V_BlurR6a_16_AVX(psrc2,ptmp2,tmp_pitch,src_row_size_16);
			psrc2 += src_pitch;
			ptmp2 += tmp_pitch;
		}
	}
	else y=ymin;

	if (ymax>6)
	{
		const int32_t ymax0=min(height_6,ymax);

		ptmp2 = ptmp+(y-6)*tmp_pitch;

		if (y<height_6)
		{
			for (; y<ymax0; y++)
			{
				JPSDR_V_BlurR6b_16_AVX(psrc2,ptmp2,tmp_pitch,src_row_size_16);
				psrc2 += src_pitch;
				ptmp2 += tmp_pitch;
			}
		}

		if (ymax>height_6)
		{
			for (; y<ymax; y++)
			{
				JPSDR_V_BlurR6c_16_AVX(psrc2,ptmp2,tmp_pitch,src_row_size_16);
				psrc2 += src_pitch;
				ptmp2 += tmp_pitch;
			}
		}
	}
	  }
	  else
	  {
    // SSE2 version
	if (ymin<6)
	{
		const int32_t ymax0=min(6,ymax);

		ptmp2 = ptmp+ymin*tmp_pitch;

	    for (y=ymin; y<ymax0; y++)
		{
			JPSDR_V_BlurR6a_16_SSE2(psrc2,ptmp2,tmp_pitch,src_row_size_16);
			psrc2 += src_pitch;
			ptmp2 += tmp_pitch;
		}
	}
	else y=ymin;

	if (ymax>6)
	{
		const int32_t ymax0=min(height_6,ymax);

		ptmp2 = ptmp+(y-6)*tmp_pitch;

		if (y<height_6)
		{
			for (; y<ymax0; y++)
			{
				JPSDR_V_BlurR6b_16_SSE2(psrc2,ptmp2,tmp_pitch,src_row_size_16);
				psrc2 += src_pitch;
				ptmp2 += tmp_pitch;
			}
		}

		if (ymax>height_6)
		{
			for (; y<ymax; y++)
			{
				JPSDR_V_BlurR6c_16_SSE2(psrc2,ptmp2,tmp_pitch,src_row_size_16);
				psrc2 += src_pitch;
				ptmp2 += tmp_pitch;
			}
		}
	}

	  }
  }
  else
  {
	  ptmp2 = ptmp+ymin*tmp_pitch;

	  for (int32_t y=ymin; y<ymax; y++)
	  {
		  memcpy(psrc2,ptmp2,src_row_size);
		  psrc2 += src_pitch;
		  ptmp2 += tmp_pitch;
	  }
  }

}


// WxH min: 1x1, mul: 1x1 (write 16x1)
// (2)/8 + (1)*4/8 + (0)*3/8
static void BlurR2_8(unsigned char *const psrc,unsigned char *const ptmp,const int32_t src_pitch,const int32_t tmp_pitch,
	 const int32_t src_height,const int32_t src_row_size,bool processH,bool processV)
{
  const int32_t src_row_size_16 = (src_row_size+0xF) & ~0xF;
  unsigned char *psrc2,*ptmp2;

  psrc2 = psrc;
  ptmp2 = ptmp;
  // Horizontal Blur
  // WxH min: 1x1, mul: 1x1 (write 16x1)
  if (processH)
  {
	  if (aWarpSharp_Enable_AVX)
	  {
	    for (int32_t y=0; y<src_height; y++)
		{
			JPSDR_H_BlurR2_8_AVX(psrc2,ptmp2,src_row_size,dq0toF);

	      psrc2 += src_pitch;
		  ptmp2 += tmp_pitch;
		}
	  }
	else
	{
		// SSE2 version
		const int32_t offsetw=src_row_size-16-2;
		int32_t src_row_size_16w = ((src_row_size-4 + 15) >> 4) << 4;
		const bool testw=(4+src_row_size_16w)>abs(src_pitch)?true:false;
		if (testw) src_row_size_16w-=16;
		const int32_t wm1=src_row_size-1,wm2=src_row_size-2,wm3=src_row_size-3,wm4=src_row_size-4;

		for (int32_t y=0; y<src_height; y++)
		{
			JPSDR_H_BlurR2_8_SSE2(psrc2+2,ptmp2+2,src_row_size_16w);
			if (testw) JPSDR_H_BlurR2a_8_SSE2(psrc2+offsetw,ptmp2+offsetw);

			uint16_t avg,avg1,avg2;

			avg1=(psrc2[0]+psrc2[1]+1) >> 1;
			avg2=(psrc2[0]+psrc2[2]+1) >> 1;
			avg=(avg2+psrc2[0]+1) >> 1;
			avg=(avg+psrc2[0]+1) >> 1;
			avg=(avg+avg1+1) >> 1;
			ptmp2[0]=(unsigned char)avg;

			avg1=(psrc2[0]+psrc2[2]+1) >> 1;
			avg2=(psrc2[0]+psrc2[3]+1) >> 1;
			avg=(avg2+psrc2[1]+1) >> 1;
			avg=(avg+psrc2[1]+1) >> 1;
			avg=(avg+avg1+1) >> 1;
			ptmp2[1]=(unsigned char)avg;

			avg1=(psrc2[wm3]+psrc2[wm1]+1) >> 1;
			avg2=(psrc2[wm4]+psrc2[wm1]+1) >> 1;
			avg=(avg2+psrc2[wm2]+1) >> 1;
			avg=(avg+psrc2[wm2]+1) >> 1;
			avg=(avg+avg1+1) >> 1;
			ptmp2[wm2]=(unsigned char)avg;

			avg1=(psrc2[wm2]+psrc2[wm1]+1) >> 1;
			avg2=(psrc2[wm3]+psrc2[wm1]+1) >> 1;
			avg=(avg2+psrc2[wm1]+1) >> 1;
			avg=(avg+psrc2[wm1]+1) >> 1;
			avg=(avg+avg1+1) >> 1;
			ptmp2[wm1]=(unsigned char)avg;

			psrc2 += src_pitch;
			ptmp2 += tmp_pitch;
		}

	  }
  }
  else
  {
	  for (int32_t y=0; y<src_height; y++)
	  {
		  memcpy(ptmp2,psrc2,src_row_size);
		  psrc2 += src_pitch;
		  ptmp2 += tmp_pitch;
	  }
  }

  psrc2 = psrc;
  ptmp2 = ptmp;
  // Vertical Blur
  // WxH min: 1x1, mul: 1x1 (write 16x1)
  if (processV)
  {
	const int32_t height_1=src_height-1,height_2=src_height-2;

	  if (aWarpSharp_Enable_AVX)
	  {
    for (int32_t y=0; y<src_height; y++)
    {
      int32_t tmp_pitchp1 = y ? -tmp_pitch : 0;
      int32_t tmp_pitchp2 = y > 1 ? (tmp_pitchp1<<1) : tmp_pitchp1;
      int32_t tmp_pitchn1 = y < height_1 ? tmp_pitch : 0;
      int32_t tmp_pitchn2 = y < height_2 ? (tmp_pitchn1<<1) : tmp_pitchn1;

	  JPSDR_V_BlurR2_8_AVX(psrc2,ptmp2,src_row_size_16,tmp_pitchp1,tmp_pitchp2,tmp_pitchn1,tmp_pitchn2);

      psrc2 += src_pitch;
      ptmp2 += tmp_pitch;
    }
	  }
	  else
	  {
	 // SSE2 version
    for (int32_t y=0; y<src_height; y++)
    {
      int32_t tmp_pitchp1 = y ? -tmp_pitch : 0;
      int32_t tmp_pitchp2 = y > 1 ? (tmp_pitchp1<<1) : tmp_pitchp1;
      int32_t tmp_pitchn1 = y < height_1 ? tmp_pitch : 0;
      int32_t tmp_pitchn2 = y < height_2 ? (tmp_pitchn1<<1) : tmp_pitchn1;

	  JPSDR_V_BlurR2_8_SSE2(psrc2,ptmp2,src_row_size_16,tmp_pitchp1,tmp_pitchp2,tmp_pitchn1,tmp_pitchn2);

      psrc2 += src_pitch;
      ptmp2 += tmp_pitch;
    }

	  }
  }
  else
  {
	  for (int32_t y=0; y<src_height; y++)
	  {
		  memcpy(psrc2,ptmp2,src_row_size);
		  psrc2 += src_pitch;
		  ptmp2 += tmp_pitch;
	  }
  }
}


// WxH min: 1x1, mul: 1x1 (write 16x1)
// (2)/8 + (1)*4/8 + (0)*3/8
static void BlurR2_16(unsigned char *const psrc,unsigned char *const ptmp,const int32_t src_pitch,const int32_t tmp_pitch,
	 const int32_t src_height,const int32_t src_row_size,bool processH,bool processV)
{
  const int32_t src_row_size_16 = (src_row_size+0xF) & ~0xF;
  unsigned char *psrc2,*ptmp2;

  psrc2 = psrc;
  ptmp2 = ptmp;
  // Horizontal Blur
  // WxH min: 1x1, mul: 1x1 (write 16x1)
  if (processH)
  {
		const int32_t offsetw=src_row_size-16-4;
		int32_t src_row_size_16w = ((src_row_size-8 + 15) >> 4) << 4;
		const bool testw=(8+src_row_size_16w)>abs(src_pitch)?true:false;
		if (testw) src_row_size_16w-=16;
		const int32_t width=src_row_size >> 1;
		const int32_t wm1=width-1,wm2=width-2,wm3=width-3,wm4=width-4;

	  if (aWarpSharp_Enable_AVX)
	  {
		for (int32_t y=0; y<src_height; y++)
		{
			JPSDR_H_BlurR2_16_AVX(psrc2+4,ptmp2+4,src_row_size_16w);
			if (testw) JPSDR_H_BlurR2a_16_AVX(psrc2+offsetw,ptmp2+offsetw);

			const uint16_t *src=(const uint16_t *)psrc2;
			uint16_t *dst=(uint16_t *)ptmp2;

			uint32_t avg,avg1,avg2;

			avg1=(src[0]+src[1]+1) >> 1;
			avg2=(src[0]+src[2]+1) >> 1;
			avg=(avg2+src[0]+1) >> 1;
			avg=(avg+src[0]+1) >> 1;
			avg=(avg+avg1+1) >> 1;
			dst[0]=(uint16_t)avg;

			avg1=(src[0]+src[2]+1) >> 1;
			avg2=(src[0]+src[3]+1) >> 1;
			avg=(avg2+src[1]+1) >> 1;
			avg=(avg+src[1]+1) >> 1;
			avg=(avg+avg1+1) >> 1;
			dst[1]=(uint16_t)avg;

			avg1=(src[wm3]+src[wm1]+1) >> 1;
			avg2=(src[wm4]+src[wm1]+1) >> 1;
			avg=(avg2+src[wm2]+1) >> 1;
			avg=(avg+src[wm2]+1) >> 1;
			avg=(avg+avg1+1) >> 1;
			dst[wm2]=(uint16_t)avg;

			avg1=(src[wm2]+src[wm1]+1) >> 1;
			avg2=(src[wm3]+src[wm1]+1) >> 1;
			avg=(avg2+src[wm1]+1) >> 1;
			avg=(avg+src[wm1]+1) >> 1;
			avg=(avg+avg1+1) >> 1;
			dst[wm1]=(uint16_t)avg;

			psrc2 += src_pitch;
			ptmp2 += tmp_pitch;
		}
	  }
	  else
	  {
		// SSE2 version
		for (int32_t y=0; y<src_height; y++)
		{
			JPSDR_H_BlurR2_16_SSE2(psrc2+4,ptmp2+4,src_row_size_16w);
			if (testw) JPSDR_H_BlurR2a_16_SSE2(psrc2+offsetw,ptmp2+offsetw);

			const uint16_t *src=(const uint16_t *)psrc2;
			uint16_t *dst=(uint16_t *)ptmp2;

			uint32_t avg,avg1,avg2;

			avg1=(src[0]+src[1]+1) >> 1;
			avg2=(src[0]+src[2]+1) >> 1;
			avg=(avg2+src[0]+1) >> 1;
			avg=(avg+src[0]+1) >> 1;
			avg=(avg+avg1+1) >> 1;
			dst[0]=(uint16_t)avg;

			avg1=(src[0]+src[2]+1) >> 1;
			avg2=(src[0]+src[3]+1) >> 1;
			avg=(avg2+src[1]+1) >> 1;
			avg=(avg+src[1]+1) >> 1;
			avg=(avg+avg1+1) >> 1;
			dst[1]=(uint16_t)avg;

			avg1=(src[wm3]+src[wm1]+1) >> 1;
			avg2=(src[wm4]+src[wm1]+1) >> 1;
			avg=(avg2+src[wm2]+1) >> 1;
			avg=(avg+src[wm2]+1) >> 1;
			avg=(avg+avg1+1) >> 1;
			dst[wm2]=(uint16_t)avg;

			avg1=(src[wm2]+src[wm1]+1) >> 1;
			avg2=(src[wm3]+src[wm1]+1) >> 1;
			avg=(avg2+src[wm1]+1) >> 1;
			avg=(avg+src[wm1]+1) >> 1;
			avg=(avg+avg1+1) >> 1;
			dst[wm1]=(uint16_t)avg;

			psrc2 += src_pitch;
			ptmp2 += tmp_pitch;
		}
	  }
  }
  else
  {
	  for (int32_t y=0; y<src_height; y++)
	  {
		  memcpy(ptmp2,psrc2,src_row_size);
		  psrc2 += src_pitch;
		  ptmp2 += tmp_pitch;
	  }
  }

  psrc2 = psrc;
  ptmp2 = ptmp;
  // Vertical Blur
  // WxH min: 1x1, mul: 1x1 (write 16x1)
  if (processV)
  {
	const int32_t height_1=src_height-1,height_2=src_height-2;

	  if (aWarpSharp_Enable_AVX)
	  {
    for (int32_t y=0; y<src_height; y++)
    {
      int32_t tmp_pitchp1 = y ? -tmp_pitch : 0;
      int32_t tmp_pitchp2 = y > 1 ? (tmp_pitchp1<<1) : tmp_pitchp1;
      int32_t tmp_pitchn1 = y < height_1 ? tmp_pitch : 0;
      int32_t tmp_pitchn2 = y < height_2 ? (tmp_pitchn1<<1) : tmp_pitchn1;

	  JPSDR_V_BlurR2_16_AVX(psrc2,ptmp2,src_row_size_16,tmp_pitchp1,tmp_pitchp2,tmp_pitchn1,tmp_pitchn2);

      psrc2 += src_pitch;
      ptmp2 += tmp_pitch;
    }
	  }
	  else
	  {
	 // SSE2 version
    for (int32_t y=0; y<src_height; y++)
    {
      int32_t tmp_pitchp1 = y ? -tmp_pitch : 0;
      int32_t tmp_pitchp2 = y > 1 ? (tmp_pitchp1<<1) : tmp_pitchp1;
      int32_t tmp_pitchn1 = y < height_1 ? tmp_pitch : 0;
      int32_t tmp_pitchn2 = y < height_2 ? (tmp_pitchn1<<1) : tmp_pitchn1;

	  JPSDR_V_BlurR2_16_SSE2(psrc2,ptmp2,src_row_size_16,tmp_pitchp1,tmp_pitchp2,tmp_pitchn1,tmp_pitchn2);

      psrc2 += src_pitch;
      ptmp2 += tmp_pitch;
    }

	  }
  }
  else
  {
	  for (int32_t y=0; y<src_height; y++)
	  {
		  memcpy(psrc2,ptmp2,src_row_size);
		  psrc2 += src_pitch;
		  ptmp2 += tmp_pitch;
	  }
  }
}


// WxH min: 1x1, mul: 1x1 (write 16x1)
// (2)/8 + (1)*4/8 + (0)*3/8
static void BlurR2_8_MT_H(unsigned char *const psrc,unsigned char *const ptmp,const int32_t src_pitch,const int32_t tmp_pitch,
	 const int32_t src_height,const int32_t src_row_size,bool process,const int32_t ymin,const int32_t ymax)
{
  unsigned char *psrc2,*ptmp2;

  psrc2 = psrc+src_pitch*ymin;
  ptmp2 = ptmp+tmp_pitch*ymin;

  // Horizontal Blur
  // WxH min: 1x1, mul: 1x1 (write 16x1)
  if (process)
  {
	  if (aWarpSharp_Enable_AVX)
	  {
	    for (int32_t y=ymin; y<ymax; y++)
		{
			JPSDR_H_BlurR2_8_AVX(psrc2,ptmp2,src_row_size,dq0toF);
			psrc2 += src_pitch;
			ptmp2 += tmp_pitch;
		}
	  }
	else
	{
		// SSE2 version
		const int32_t offsetw=src_row_size-16-2;
		int32_t src_row_size_16w = ((src_row_size-4 + 15) >> 4) << 4;
		const bool testw=(4+src_row_size_16w)>abs(src_pitch)?true:false;
		if (testw) src_row_size_16w-=16;
		const int32_t wm1=src_row_size-1,wm2=src_row_size-2,wm3=src_row_size-3,wm4=src_row_size-4;

		for (int32_t y=ymin; y<ymax; y++)
		{
			JPSDR_H_BlurR2_8_SSE2(psrc2+2,ptmp2+2,src_row_size_16w);
			if (testw) JPSDR_H_BlurR2a_8_SSE2(psrc2+offsetw,ptmp2+offsetw);

			uint16_t avg,avg1,avg2;

			avg1=(psrc2[0]+psrc2[1]+1) >> 1;
			avg2=(psrc2[0]+psrc2[2]+1) >> 1;
			avg=(avg2+psrc2[0]+1) >> 1;
			avg=(avg+psrc2[0]+1) >> 1;
			avg=(avg+avg1+1) >> 1;
			ptmp2[0]=(unsigned char)avg;

			avg1=(psrc2[0]+psrc2[2]+1) >> 1;
			avg2=(psrc2[0]+psrc2[3]+1) >> 1;
			avg=(avg2+psrc2[1]+1) >> 1;
			avg=(avg+psrc2[1]+1) >> 1;
			avg=(avg+avg1+1) >> 1;
			ptmp2[1]=(unsigned char)avg;

			avg1=(psrc2[wm3]+psrc2[wm1]+1) >> 1;
			avg2=(psrc2[wm4]+psrc2[wm1]+1) >> 1;
			avg=(avg2+psrc2[wm2]+1) >> 1;
			avg=(avg+psrc2[wm2]+1) >> 1;
			avg=(avg+avg1+1) >> 1;
			ptmp2[wm2]=(unsigned char)avg;

			avg1=(psrc2[wm2]+psrc2[wm1]+1) >> 1;
			avg2=(psrc2[wm3]+psrc2[wm1]+1) >> 1;
			avg=(avg2+psrc2[wm1]+1) >> 1;
			avg=(avg+psrc2[wm1]+1) >> 1;
			avg=(avg+avg1+1) >> 1;
			ptmp2[wm1]=(unsigned char)avg;

			psrc2 += src_pitch;
			ptmp2 += tmp_pitch;
		}
	  }
  }
  else
  {
	  for (int32_t y=ymin; y<ymax; y++)
	  {
		  memcpy(ptmp2,psrc2,src_row_size);
		  psrc2 += src_pitch;
		  ptmp2 += tmp_pitch;
	  }
  }
}


// WxH min: 1x1, mul: 1x1 (write 16x1)
// (2)/8 + (1)*4/8 + (0)*3/8
static void BlurR2_16_MT_H(unsigned char *const psrc,unsigned char *const ptmp,const int32_t src_pitch,const int32_t tmp_pitch,
	 const int32_t src_height,const int32_t src_row_size,bool process,const int32_t ymin,const int32_t ymax)
{
  unsigned char *psrc2,*ptmp2;

  psrc2 = psrc+src_pitch*ymin;
  ptmp2 = ptmp+tmp_pitch*ymin;

  // Horizontal Blur
  // WxH min: 1x1, mul: 1x1 (write 16x1)
  if (process)
  {
		const int32_t offsetw=src_row_size-16-4;
		int32_t src_row_size_16w = ((src_row_size-8 + 15) >> 4) << 4;
		const bool testw=(8+src_row_size_16w)>abs(src_pitch)?true:false;
		if (testw) src_row_size_16w-=16;
		const int32_t width=src_row_size >> 1;
		const int32_t wm1=width-1,wm2=width-2,wm3=width-3,wm4=width-4;

	  if (aWarpSharp_Enable_AVX)
	  {
		for (int32_t y=ymin; y<ymax; y++)
		{
			JPSDR_H_BlurR2_16_AVX(psrc2+4,ptmp2+4,src_row_size_16w);
			if (testw) JPSDR_H_BlurR2a_16_AVX(psrc2+offsetw,ptmp2+offsetw);

			const uint16_t *src=(const uint16_t *)psrc2;
			uint16_t *dst=(uint16_t *)ptmp2;

			uint32_t avg,avg1,avg2;

			avg1=(src[0]+src[1]+1) >> 1;
			avg2=(src[0]+src[2]+1) >> 1;
			avg=(avg2+src[0]+1) >> 1;
			avg=(avg+src[0]+1) >> 1;
			avg=(avg+avg1+1) >> 1;
			dst[0]=(uint16_t)avg;

			avg1=(src[0]+src[2]+1) >> 1;
			avg2=(src[0]+src[3]+1) >> 1;
			avg=(avg2+src[1]+1) >> 1;
			avg=(avg+src[1]+1) >> 1;
			avg=(avg+avg1+1) >> 1;
			dst[1]=(uint16_t)avg;

			avg1=(src[wm3]+src[wm1]+1) >> 1;
			avg2=(src[wm4]+src[wm1]+1) >> 1;
			avg=(avg2+src[wm2]+1) >> 1;
			avg=(avg+src[wm2]+1) >> 1;
			avg=(avg+avg1+1) >> 1;
			dst[wm2]=(uint16_t)avg;

			avg1=(src[wm2]+src[wm1]+1) >> 1;
			avg2=(src[wm3]+src[wm1]+1) >> 1;
			avg=(avg2+src[wm1]+1) >> 1;
			avg=(avg+src[wm1]+1) >> 1;
			avg=(avg+avg1+1) >> 1;
			dst[wm1]=(uint16_t)avg;

			psrc2 += src_pitch;
			ptmp2 += tmp_pitch;
		}
	  }
	  else
	  {
		// SSE2 version
		for (int32_t y=ymin; y<ymax; y++)
		{
			JPSDR_H_BlurR2_16_SSE2(psrc2+4,ptmp2+4,src_row_size_16w);
			if (testw) JPSDR_H_BlurR2a_16_SSE2(psrc2+offsetw,ptmp2+offsetw);

			const uint16_t *src=(const uint16_t *)psrc2;
			uint16_t *dst=(uint16_t *)ptmp2;

			uint32_t avg,avg1,avg2;

			avg1=(src[0]+src[1]+1) >> 1;
			avg2=(src[0]+src[2]+1) >> 1;
			avg=(avg2+src[0]+1) >> 1;
			avg=(avg+src[0]+1) >> 1;
			avg=(avg+avg1+1) >> 1;
			dst[0]=(uint16_t)avg;

			avg1=(src[0]+src[2]+1) >> 1;
			avg2=(src[0]+src[3]+1) >> 1;
			avg=(avg2+src[1]+1) >> 1;
			avg=(avg+src[1]+1) >> 1;
			avg=(avg+avg1+1) >> 1;
			dst[1]=(uint16_t)avg;

			avg1=(src[wm3]+src[wm1]+1) >> 1;
			avg2=(src[wm4]+src[wm1]+1) >> 1;
			avg=(avg2+src[wm2]+1) >> 1;
			avg=(avg+src[wm2]+1) >> 1;
			avg=(avg+avg1+1) >> 1;
			dst[wm2]=(uint16_t)avg;

			avg1=(src[wm2]+src[wm1]+1) >> 1;
			avg2=(src[wm3]+src[wm1]+1) >> 1;
			avg=(avg2+src[wm1]+1) >> 1;
			avg=(avg+src[wm1]+1) >> 1;
			avg=(avg+avg1+1) >> 1;
			dst[wm1]=(uint16_t)avg;

			psrc2 += src_pitch;
			ptmp2 += tmp_pitch;
		}

	  }
  }
  else
  {
	  for (int32_t y=ymin; y<ymax; y++)
	  {
		  memcpy(ptmp2,psrc2,src_row_size);
		  psrc2 += src_pitch;
		  ptmp2 += tmp_pitch;
	  }
  }
}


// WxH min: 1x1, mul: 1x1 (write 16x1)
// (2)/8 + (1)*4/8 + (0)*3/8
static void BlurR2_8_MT_V(unsigned char *const psrc,unsigned char *const ptmp,const int32_t src_pitch,const int32_t tmp_pitch,
	 const int32_t src_height,const int32_t src_row_size,bool process,const int32_t ymin,const int32_t ymax)
{
  const int32_t src_row_size_16 = (src_row_size+0xF) & ~0xF;
  unsigned char *psrc2,*ptmp2;

  psrc2 = psrc+src_pitch*ymin;
  ptmp2 = ptmp+tmp_pitch*ymin;

  // Vertical Blur
  // WxH min: 1x1, mul: 1x1 (write 16x1)
  if (process)
  {
	const int32_t height_1=src_height-1,height_2=src_height-2;

	  if (aWarpSharp_Enable_AVX)
	  {
    for (int32_t y=ymin; y<ymax; y++)
    {
      int32_t tmp_pitchp1 = y ? -tmp_pitch : 0;
      int32_t tmp_pitchp2 = y > 1 ? (tmp_pitchp1<<1) : tmp_pitchp1;
      int32_t tmp_pitchn1 = y < height_1 ? tmp_pitch : 0;
      int32_t tmp_pitchn2 = y < height_2 ? (tmp_pitchn1<<1) : tmp_pitchn1;

	  JPSDR_V_BlurR2_8_AVX(psrc2,ptmp2,src_row_size_16,tmp_pitchp1,tmp_pitchp2,tmp_pitchn1,tmp_pitchn2);

      psrc2 += src_pitch;
      ptmp2 += tmp_pitch;
    }
	  }
	  else
	  {
	 // SSE2 version
    for (int32_t y=ymin; y<ymax; y++)
    {
      int32_t tmp_pitchp1 = y ? -tmp_pitch : 0;
      int32_t tmp_pitchp2 = y > 1 ? (tmp_pitchp1<<1) : tmp_pitchp1;
      int32_t tmp_pitchn1 = y < height_1 ? tmp_pitch : 0;
      int32_t tmp_pitchn2 = y < height_2 ? (tmp_pitchn1<<1) : tmp_pitchn1;

	  JPSDR_V_BlurR2_8_SSE2(psrc2,ptmp2,src_row_size_16,tmp_pitchp1,tmp_pitchp2,tmp_pitchn1,tmp_pitchn2);

      psrc2 += src_pitch;
      ptmp2 += tmp_pitch;
    }

	  }
  }
  else
  {
	  for (int32_t y=ymin; y<ymax; y++)
	  {
		  memcpy(psrc2,ptmp2,src_row_size);
		  psrc2 += src_pitch;
		  ptmp2 += tmp_pitch;
	  }
  }
}


// WxH min: 1x1, mul: 1x1 (write 16x1)
// (2)/8 + (1)*4/8 + (0)*3/8
static void BlurR2_16_MT_V(unsigned char *const psrc,unsigned char *const ptmp,const int32_t src_pitch,const int32_t tmp_pitch,
	 const int32_t src_height,const int32_t src_row_size,bool process,const int32_t ymin,const int32_t ymax)
{
  const int32_t src_row_size_16 = (src_row_size+0xF) & ~0xF;
  unsigned char *psrc2,*ptmp2;

  psrc2 = psrc+src_pitch*ymin;
  ptmp2 = ptmp+tmp_pitch*ymin;

  // Vertical Blur
  // WxH min: 1x1, mul: 1x1 (write 16x1)
  if (process)
  {
	const int32_t height_1=src_height-1,height_2=src_height-2;

	  if (aWarpSharp_Enable_AVX)
	  {
    for (int32_t y=ymin; y<ymax; y++)
    {
      int32_t tmp_pitchp1 = y ? -tmp_pitch : 0;
      int32_t tmp_pitchp2 = y > 1 ? (tmp_pitchp1<<1) : tmp_pitchp1;
      int32_t tmp_pitchn1 = y < height_1 ? tmp_pitch : 0;
      int32_t tmp_pitchn2 = y < height_2 ? (tmp_pitchn1<<1) : tmp_pitchn1;

	  JPSDR_V_BlurR2_16_AVX(psrc2,ptmp2,src_row_size_16,tmp_pitchp1,tmp_pitchp2,tmp_pitchn1,tmp_pitchn2);

      psrc2 += src_pitch;
      ptmp2 += tmp_pitch;
    }
	  }
	  else
	  {
	 // SSE2 version
    for (int32_t y=ymin; y<ymax; y++)
    {
      int32_t tmp_pitchp1 = y ? -tmp_pitch : 0;
      int32_t tmp_pitchp2 = y > 1 ? (tmp_pitchp1<<1) : tmp_pitchp1;
      int32_t tmp_pitchn1 = y < height_1 ? tmp_pitch : 0;
      int32_t tmp_pitchn2 = y < height_2 ? (tmp_pitchn1<<1) : tmp_pitchn1;

	  JPSDR_V_BlurR2_16_SSE2(psrc2,ptmp2,src_row_size_16,tmp_pitchp1,tmp_pitchp2,tmp_pitchn1,tmp_pitchn2);

      psrc2 += src_pitch;
      ptmp2 += tmp_pitch;
    }

	  }
  }
  else
  {
	  for (int32_t y=ymin; y<ymax; y++)
	  {
		  memcpy(psrc2,ptmp2,src_row_size);
		  psrc2 += src_pitch;
		  ptmp2 += tmp_pitch;
	  }
  }
}


template<typename pixel_t>
static void GuideChroma_411_c(const pixel_t *py,pixel_t *pu, const int32_t src_pitch_y,const int32_t dst_pitch_uv,
    const int32_t dst_width_uv,const int32_t ymin, const int32_t ymax,bool cplace_mpeg2_flag)
{
    py+=src_pitch_y*ymin;
    pu+=dst_pitch_uv*ymin;

    // MPEG-2 chroma placement
    if (cplace_mpeg2_flag)
    {
        for (int32_t y=ymin; y<ymax; y++)
        {
            // Left edge
            pu[0]=static_cast<pixel_t>((10*py[0]+3*py[1]+2*py[2]+py[3]+8)>>4);

            for (int32_t x=1; x<dst_width_uv; x++)
            {
                const int32_t x_4=x<<2;

                pu[x]=static_cast<pixel_t>(
                    (py[x_4-3]+2*py[x_4-2]+3*py[x_4-1]
                    +4*py[x_4]+3*py[x_4+1]+2*py[x_4+2]
                    +py[x_4+3]+8)>>4);
            }

            py+=src_pitch_y;
            pu+=dst_pitch_uv;
        }
    }

    // MPEG-1 chroma placement
    else
    {
        for (int32_t y=ymin; y<ymax; y++)
        {
            for (int32_t x=0; x<dst_width_uv; x++)
            {
                const int32_t x_4=x<<2;

                pu[x]=static_cast<pixel_t>(
                    (py[x_4]+py[x_4+1]+py[x_4+2]
                    +py[x_4+3]+2)>>2);
            }

            py+=src_pitch_y;
            pu+=dst_pitch_uv;
        }
    }
}


static bool GuideChroma_8(const unsigned char *py,unsigned char *pu,const int32_t src_pitch_y,const int32_t dst_pitch_uv,
	const int32_t dst_height_uv,const int32_t dst_width_uv,const int32_t subspl_dst_h_l2,
	const int32_t subspl_dst_v_l2,bool cplace_mpeg2_flag)
{
  const int32_t width_uv_8 = -((dst_width_uv + 7) & ~7);
  const int32_t src_pitch_y2=src_pitch_y << 1;

  // 4:2:0
  if ((subspl_dst_h_l2==1) && (subspl_dst_v_l2==1))
  {
    // MPEG-2 chroma placement
    if (cplace_mpeg2_flag)
    {
      for (int32_t y=0; y<dst_height_uv; y++)
      {
        int32_t c2 = py[0]+py[src_pitch_y];

        for (int32_t x=0; x<dst_width_uv; x++)
        {
		  const int32_t x_2=x << 1;
          const int32_t c0=c2;
          const int32_t c1=py[x_2]+py[src_pitch_y+x_2];
          c2 = py[x_2+1]+py[src_pitch_y+x_2+1];
          pu[x] = static_cast <unsigned char> ((c0 + (c1<<1) + c2 + 4) >> 3);
        }
        py += src_pitch_y2;
        pu += dst_pitch_uv;
      }
    }

    // MPEG-1
    else
    {
		if (aWarpSharp_Enable_AVX)
		{
			for (int32_t y=0; y<dst_height_uv; y++)
	        {
				JPSDR_GuideChroma1_8_AVX(py,pu,src_pitch_y,width_uv_8);

				py += src_pitch_y2;
				pu += dst_pitch_uv;
			}
		}
		else
		{
			// SSE2 version
			for (int32_t y=0; y<dst_height_uv; y++)
			{
				JPSDR_GuideChroma1_8_SSE2(py,pu,src_pitch_y,width_uv_8);

				py += src_pitch_y2;
				pu += dst_pitch_uv;
			}
		}
    }	// MPEG-1

	return(true);
  }

  // 4:2:2
  else if ((subspl_dst_h_l2==1) && (subspl_dst_v_l2==0))
  {
    // MPEG-2 chroma placement
    if (cplace_mpeg2_flag)
    {
      for (int32_t y=0; y<dst_height_uv; y++)
      {
        int32_t c2 = py[0];

        for (int32_t x=0; x<dst_width_uv; x++)
        {
		  const int32_t x_2=x<<1;
          const int32_t c0=c2;
          const int32_t c1=py[x_2];

          c2 = py[x_2+1];
          pu[x] = static_cast <unsigned char> ((c0 + (c1 << 1) + c2 + 2) >> 2);
        }
        py += src_pitch_y;
        pu += dst_pitch_uv;
      }
    }

    // MPEG-1
    else
    {
		if (aWarpSharp_Enable_AVX)
		{
			for (int32_t y=0; y<dst_height_uv; y++)
			{
				JPSDR_GuideChroma2_8_AVX(py,pu,width_uv_8);

				py += src_pitch_y;
				pu += dst_pitch_uv;
			}
		}
		else
		{
			// SSE2 version
			for (int32_t y=0; y<dst_height_uv; y++)
			{
				JPSDR_GuideChroma2_8_SSE2(py,pu,width_uv_8);

				py += src_pitch_y;
				pu += dst_pitch_uv;
			}
		}
    }	// MPEG-1

	return(true);
  }

  // 4:1:1
  else if ((subspl_dst_h_l2==2) && (subspl_dst_v_l2==0))
  {
    GuideChroma_411_c<uint8_t>(py,pu,src_pitch_y,
		dst_pitch_uv,dst_width_uv,0,dst_height_uv,
        cplace_mpeg2_flag);

    return(true);
  }

  // 4:4:4
  else if ((subspl_dst_h_l2==0) && (subspl_dst_v_l2==0))
  {
    for (int32_t y=0; y<dst_height_uv; y++)
    {
		memcpy(pu,py,dst_width_uv);
		pu+=dst_pitch_uv;
		py+=src_pitch_y;
    }

	return(true);
  }

  else return(false);
}


static bool GuideChroma_16(const unsigned char *py_,unsigned char *pu_,const int32_t src_pitch_y,const int32_t dst_pitch_uv,
	const int32_t dst_height_uv,const int32_t dst_width_uv,const int32_t subspl_dst_h_l2,
	const int32_t subspl_dst_v_l2,bool cplace_mpeg2_flag)
{
  const int32_t src_pitch_y2=src_pitch_y >> 1;
  const int32_t dst_pitch_uv2 = dst_pitch_uv >> 1;
  const int32_t dst_width_uv2 = dst_width_uv << 1;
  const uint16_t *py=(const uint16_t *)py_;
  uint16_t *pu=(uint16_t *)pu_;
  const int32_t width_uv_8 = -((dst_width_uv2 + 7) & ~7);

  // 4:2:0
  if ((subspl_dst_h_l2==1) && (subspl_dst_v_l2==1))
  {
    // MPEG-2 chroma placement
    if (cplace_mpeg2_flag)
    {
      for (int32_t y=0; y<dst_height_uv; y++)
      {
        int32_t c2 = py[0]+py[src_pitch_y2];

        for (int32_t x=0; x<dst_width_uv; x++)
        {
		  const int32_t x_2=x << 1;
          const int32_t c0=c2;
          const int32_t c1=py[x_2]+py[src_pitch_y2+x_2];
          c2 = py[x_2+1]+py[src_pitch_y2+x_2+1];
          pu[x] = static_cast <uint16_t> ((c0 + (c1<<1) + c2 + 4) >> 3);
        }
        py += src_pitch_y;
        pu += dst_pitch_uv2;
      }
    }

    // MPEG-1
    else
    {
		if (aWarpSharp_Enable_AVX)
		{
			for (int32_t y=0; y<dst_height_uv; y++)
	        {
				JPSDR_GuideChroma1_16_AVX(py,pu,src_pitch_y,width_uv_8);

				py += src_pitch_y;
				pu += dst_pitch_uv2;
			}
		}
		else
		{
	        for (int32_t y=0; y<dst_height_uv; y++)
		    {
				for (int32_t x=0; x<dst_width_uv; x++)
				{
					const int32_t x_2=x << 1;
					const int avg1=(py[x_2]+py[x_2+1]+1)>>1;
					const int avg2=(py[src_pitch_y2+x_2]+py[src_pitch_y2+x_2+1]+1)>>1;
					pu[x]= static_cast <uint16_t> ((avg1 + avg2 + 1) >> 1);
				}
		      py += src_pitch_y;
			  pu += dst_pitch_uv2;
			}
		}
    }	// MPEG-1

	return(true);
  }

  // 4:2:2
  else if ((subspl_dst_h_l2==1) && (subspl_dst_v_l2==0))
  {
    // MPEG-2 chroma placement
    if (cplace_mpeg2_flag)
    {
      for (int32_t y=0; y<dst_height_uv; y++)
      {
        int32_t c2 = py[0];

        for (int32_t x=0; x<dst_width_uv; x++)
        {
		  const int32_t x_2=x<<1;
          const int32_t c0=c2;
          const int32_t c1=py[x_2];

          c2 = py[x_2+1];
          pu[x] = static_cast <uint16_t> ((c0 + (c1 << 1) + c2 + 2) >> 2);
        }
        py += src_pitch_y2;
        pu += dst_pitch_uv2;
      }
    }

    // MPEG-1
    else
    {
		if (aWarpSharp_Enable_AVX)
		{
			for (int32_t y=0; y<dst_height_uv; y++)
			{
				JPSDR_GuideChroma2_16_AVX(py,pu,width_uv_8);

				py += src_pitch_y2;
				pu += dst_pitch_uv2;
			}
		}
		else
		{
	        for (int32_t y=0; y<dst_height_uv; y++)
		    {
				for (int32_t x=0; x<dst_width_uv; x++)
				{
					const int32_t x_2=x << 1;
					pu[x] = static_cast <uint16_t> ((py[x_2]+py[x_2+1]+1)>>1);
				}
			py += src_pitch_y2;
			pu += dst_pitch_uv2;
			}
		}
    }	// MPEG-1

	return(true);
  }

  // 4:1:1
  else if ((subspl_dst_h_l2==2) && (subspl_dst_v_l2==0))
  {
    GuideChroma_411_c<uint16_t>(py,pu,src_pitch_y2,
		dst_pitch_uv2,dst_width_uv,0,dst_height_uv,
        cplace_mpeg2_flag);

    return(true);
  }
 
  // 4:4:4
  else if ((subspl_dst_h_l2==0) && (subspl_dst_v_l2==0))
  {
    for (int32_t y=0; y<dst_height_uv; y++)
    {
		memcpy(pu,py,dst_width_uv2);
		pu+=dst_pitch_uv2;
		py+=src_pitch_y2;
    }

	return(true);
  }

  else return(false);
}


void GuideChroma_8_MT(const unsigned char *py,unsigned char *pu,const int32_t src_pitch_y,const int32_t dst_pitch_uv,
	const int32_t dst_height_uv,const int32_t dst_width_uv,const int32_t subspl_dst_h_l2,
	const int32_t subspl_dst_v_l2,bool cplace_mpeg2_flag,const int32_t ymin,const int32_t ymax)
{
  const int32_t width_uv_8 = -((dst_width_uv + 7) & ~7);
  const int32_t src_pitch_y2=src_pitch_y << 1;
  
  // 4:2:0
  if ((subspl_dst_h_l2==1) && (subspl_dst_v_l2==1))
  {
	  py += src_pitch_y2*ymin;
	  pu += dst_pitch_uv*ymin;
    // MPEG-2 chroma placement
    if (cplace_mpeg2_flag)
    {
      for (int32_t y=ymin; y<ymax; y++)
      {
        int32_t c2 = py[0]+py[src_pitch_y];

        for (int32_t x=0; x<dst_width_uv; x++)
        {
		  const int32_t x_2=x << 1;
          const int32_t c0=c2;
          const int32_t c1=py[x_2]+py[src_pitch_y+x_2];
          c2 = py[x_2+1]+py[src_pitch_y+x_2+1];
          pu[x] = static_cast <unsigned char> ((c0 + (c1<<1) + c2 + 4) >> 3);
        }
        py += src_pitch_y2;
        pu += dst_pitch_uv;
      }
    }

    // MPEG-1
    else
    {
		if (aWarpSharp_Enable_AVX)
		{
		    for (int32_t y=ymin; y<ymax; y++)
			{
				JPSDR_GuideChroma1_8_AVX(py,pu,src_pitch_y,width_uv_8);

				py += src_pitch_y2;
				pu += dst_pitch_uv;
			}
		}
		else
		{
	        // SSE2 version
		    for (int32_t y=ymin; y<ymax; y++)
			{
				JPSDR_GuideChroma1_8_SSE2(py,pu,src_pitch_y,width_uv_8);

				py += src_pitch_y2;
				pu += dst_pitch_uv;
			}
		}
    }	// MPEG-1
  }

  // 4:2:2
  else if ((subspl_dst_h_l2==1) && (subspl_dst_v_l2==0))
  {
	  py += src_pitch_y*ymin;
	  pu += dst_pitch_uv*ymin;

    // MPEG-2 chroma placement
    if (cplace_mpeg2_flag)
    {
      for (int32_t y=ymin; y<ymax; y++)
      {
        int32_t c2 = py[0];

        for (int32_t x=0; x<dst_width_uv; x++)
        {
		  const int32_t x_2=x<<1;
          const int32_t c0=c2;
          const int32_t c1=py[x_2];

          c2 = py[x_2+1];
          pu[x] = static_cast <unsigned char> ((c0 + (c1 << 1) + c2 + 2) >> 2);
        }
        py += src_pitch_y;
        pu += dst_pitch_uv;
      }
    }

    // MPEG-1
    else
    {
		if (aWarpSharp_Enable_AVX)
		{
			for (int32_t y=ymin; y<ymax; y++)
			{
				JPSDR_GuideChroma2_8_AVX(py,pu,width_uv_8);

				py += src_pitch_y;
				pu += dst_pitch_uv;
			}
		}
		else
		{
			// SSE2 version
			for (int32_t y=ymin; y<ymax; y++)
			{
				JPSDR_GuideChroma2_8_SSE2(py,pu,width_uv_8);

				py += src_pitch_y;
				pu += dst_pitch_uv;
			}
		}
    }	// MPEG-1

  }

  // 4:1:1
  else if ((subspl_dst_h_l2==2) && (subspl_dst_v_l2==0))
  {
    GuideChroma_411_c<uint8_t>(py,pu,src_pitch_y,
        dst_pitch_uv,dst_width_uv,ymin,ymax,
        cplace_mpeg2_flag);
  }

  // 4:4:4
  else if ((subspl_dst_h_l2==0) && (subspl_dst_v_l2==0))
  {
	  py += src_pitch_y*ymin;
	  pu += dst_pitch_uv*ymin;

    for (int32_t y=ymin; y<ymax; y++)
    {
		memcpy(pu,py,dst_width_uv);
		pu+=dst_pitch_uv;
		py+=src_pitch_y;
    }
  }

}


void GuideChroma_16_MT(const unsigned char *py_,unsigned char *pu_,const int32_t src_pitch_y,const int32_t dst_pitch_uv,
	const int32_t dst_height_uv,const int32_t dst_width_uv,const int32_t subspl_dst_h_l2,
	const int32_t subspl_dst_v_l2,bool cplace_mpeg2_flag,const int32_t ymin,const int32_t ymax)
{
  const int32_t src_pitch_y2=src_pitch_y >> 1;
  const int32_t dst_pitch_uv2 = dst_pitch_uv >> 1;
  const int32_t dst_width_uv2 = dst_width_uv << 1;
  const uint16_t *py=(const uint16_t *)py_;
  uint16_t *pu=(uint16_t *)pu_;
  const int32_t width_uv_8 = -((dst_width_uv2 + 7) & ~7);
  
  // 4:2:0
  if ((subspl_dst_h_l2==1) && (subspl_dst_v_l2==1))
  {
	  py += src_pitch_y*ymin;
	  pu += dst_pitch_uv2*ymin;
    // MPEG-2 chroma placement
    if (cplace_mpeg2_flag)
    {
      for (int32_t y=ymin; y<ymax; y++)
      {
        int32_t c2 = py[0]+py[src_pitch_y2];

        for (int32_t x=0; x<dst_width_uv; x++)
        {
		  const int32_t x_2=x << 1;
          const int32_t c0=c2;
          const int32_t c1=py[x_2]+py[src_pitch_y2+x_2];

          c2 = py[x_2+1]+py[src_pitch_y2+x_2+1];
          pu[x] = static_cast <uint16_t> ((c0 + (c1<<1) + c2 + 4) >> 3);
        }
        py += src_pitch_y;
        pu += dst_pitch_uv2;
      }
    }

    // MPEG-1
    else
    {
		if (aWarpSharp_Enable_AVX)
		{
			for (int32_t y=ymin; y<ymax; y++)
	        {
				JPSDR_GuideChroma1_16_AVX(py,pu,src_pitch_y,width_uv_8);

				py += src_pitch_y;
				pu += dst_pitch_uv2;
			}
		}
		else
		{
			for (int32_t y=ymin; y<ymax; y++)
			{
				for (int32_t x=0; x<dst_width_uv; x++)
				{
					const int32_t x_2=x << 1;
					const int avg1=(py[x_2]+py[x_2+1]+1)>>1;
					const int avg2=(py[src_pitch_y2+x_2]+py[src_pitch_y2+x_2+1]+1)>>1;

					pu[x]= static_cast <uint16_t> ((avg1 + avg2 + 1) >> 1);
				}
				py += src_pitch_y;
				pu += dst_pitch_uv2;
			}
		}
    }	// MPEG-1
  }

  // 4:2:2
  else if ((subspl_dst_h_l2==1) && (subspl_dst_v_l2==0))
  {
	  py += src_pitch_y2*ymin;
	  pu += dst_pitch_uv2*ymin;

    // MPEG-2 chroma placement
    if (cplace_mpeg2_flag)
    {
      for (int32_t y=ymin; y<ymax; y++)
      {
        int32_t c2 = py[0];

        for (int32_t x=0; x<dst_width_uv; x++)
        {
		  const int32_t x_2=x<<1;
          const int32_t c0=c2;
          const int32_t c1=py[x_2];

          c2 = py[x_2+1];
          pu[x] = static_cast <uint16_t> ((c0 + (c1 << 1) + c2 + 2) >> 2);
        }
        py += src_pitch_y2;
        pu += dst_pitch_uv2;
      }
    }

    // MPEG-1
    else
    {
		if (aWarpSharp_Enable_AVX)
		{
			for (int32_t y=ymin; y<ymax; y++)
			{
				JPSDR_GuideChroma2_16_AVX(py,pu,width_uv_8);

				py += src_pitch_y2;
				pu += dst_pitch_uv2;
			}
		}
		else
		{
			for (int32_t y=ymin; y<ymax; y++)
			{
				for (int32_t x=0; x<dst_width_uv; x++)
				{
					const int32_t x_2=x << 1;

					pu[x] = static_cast <uint16_t> ((py[x_2]+py[x_2+1]+1)>>1);
				}
				py += src_pitch_y2;
				pu += dst_pitch_uv2;
			}
		}
    }	// MPEG-1

  }

  // 4:1:1
  else if ((subspl_dst_h_l2==2) && (subspl_dst_v_l2==0))
  {
    GuideChroma_411_c<uint16_t>(py,pu,src_pitch_y2,
        dst_pitch_uv2,dst_width_uv,ymin,ymax,
        cplace_mpeg2_flag);
  }

  // 4:4:4
  else if ((subspl_dst_h_l2==0) && (subspl_dst_v_l2==0))
  {
	  py += src_pitch_y2*ymin;
	  pu += dst_pitch_uv2*ymin;

    for (int32_t y=ymin; y<ymax; y++)
    {
		memcpy(pu,py,dst_width_uv2);
		pu+=dst_pitch_uv2;
		py+=src_pitch_y2;
    }
  }

}


static bool GuideChroma_Test(const int32_t subspl_dst_h_l2,const int32_t subspl_dst_v_l2)
{
  // 4:2:0
  if ((subspl_dst_h_l2==1) && (subspl_dst_v_l2==1))
  {
	return(true);
  }

  // 4:2:2
  else if ((subspl_dst_h_l2==1) && (subspl_dst_v_l2==0))
  {
	return(true);
  }

  // 4:1:1
  else if ((subspl_dst_h_l2==2) && (subspl_dst_v_l2==0))
  {
    return(true);
  }

  // 4:4:4
  else if ((subspl_dst_h_l2==0) && (subspl_dst_v_l2==0))
  {
	return(true);
  }
  else return(false);
}


static void SetPlane(PVideoFrame &dst,const int plane,const uint16_t value, const VideoInfo &dst_vi)
{
  const int dst_pitch = dst->GetPitch(plane);
  unsigned char *pdst = dst->GetWritePtr(plane);
  const int dst_row_size = dst->GetRowSize(plane);
  int height = dst->GetHeight(plane);

  if (dst_pitch == dst_row_size)
    memset(pdst, value, dst_pitch*height);
  else
    for (; height--; pdst += dst_pitch)
      memset(pdst, value, dst_row_size);
}


static void SetPlane_16(PVideoFrame &dst, int plane,const uint16_t value, const VideoInfo &dst_vi)
{
  const int dst_pitch = dst->GetPitch(plane);
  unsigned char *pdst = dst->GetWritePtr(plane);
  const int width = dst->GetRowSize(plane) >> 1;
  int height = dst->GetHeight(plane);

    for (; height--; pdst += dst_pitch)
	{
		uint16_t *p=(uint16_t *)pdst;

		for(uint16_t i=0; i<width; i++)
			*p++=value;
	}
}


// **********************************************************************************************************
// New functions: 32 bits float, mask=1 (MarcFD's edge mask), type 2..4 (MarcFD's blurs), wmode=1 (MarcFD's warp)
// and original=true. Row kernels (C and SSE4.1), stages run by the thread pool (f_process FP_BASE..) and the
// processing of the frames.
// **********************************************************************************************************

// AWX_CPP_BEGIN
namespace awx
{
namespace impl
{

struct FalseT {};
struct TrueT {};

// Integer samples carry thresholds, pixel_max... as int, float samples as float.
template<typename T> struct SampleTraits { typedef int N; typedef FalseT Tag; enum { isFloat=0, sel=(sizeof(T)==1) ? 0:1 }; };
template<> struct SampleTraits<float> { typedef float N; typedef TrueT Tag; enum { isFloat=1, sel=2 }; };

// ***************************************************************************************
// Scalar reference formulas. The SIMD kernels give bit-identical results.
// ***************************************************************************************

// Rounded average (pavgb/pavgw); float: exact mean.
inline int avg(int a,int b) { return (a+b+1) >> 1; }
inline float avg(float a,float b) { return (a+b)*0.5f; }

inline int absd(int a,int b) { return std::abs(a-b); }
inline float absd(float a,float b) { return std::fabs(a-b); }

template<typename T>
inline typename SampleTraits<T>::N load(const T *p,int i) { return static_cast<typename SampleTraits<T>::N>(p[i]); }

// Edge strength of one sample from its 3x3 neighbourhood (u = row above, m = row, d = row below; l, c, r = columns).
// The saturating steps of aWarpSharp2 (paddusb) give min(value,thresh) for any thresh<=pixel_max.
template<typename N>
inline N sobelPx(N ul,N uc,N ur,N ml,N mr,N dl,N dc,N dr,N thresh,N pmax)
{
	const N v=absd(avg(uc,avg(ul,ur)),avg(dc,avg(dl,dr)));
	const N h=absd(avg(ml,avg(dl,ul)),avg(mr,avg(dr,ur)));
	N a=(std::min)(N(v+h),pmax);

	a=(std::min)(N(a+(std::max)(h,v)),pmax);
	a=(std::min)(N((std::min)(N(a+a),pmax)+a),pmax);
	a=(std::min)(N(a+a),pmax);
	return (std::min)(a,thresh);
}

template<typename T>
void sobelRowScalar(const T *u,const T *m,const T *d,T *dst,int x0,int x1,typename SampleTraits<T>::N thresh,
	typename SampleTraits<T>::N pmax)
{
	for (int x=x0; x<x1; x++)
		dst[x]=static_cast<T>(sobelPx(load(u,x-1),load(u,x),load(u,x+1),load(m,x-1),load(m,x+1),load(d,x-1),
			load(d,x),load(d,x+1),thresh,pmax));
}

// MarcFD's edge mask of one sample: the gradient sum wraps around (integer: & wrap, float: minus wrap once it
// reaches wrap), then x3, + |h-v|, x3, each clamped at pixel_max. The right side of h averages all four corners.
inline int wrapSum(int s,int wrap) { return s & wrap; }
inline float wrapSum(float s,float wrap) { return (s>=wrap) ? (s-wrap):s; }

template<typename N>
inline N sobelOrigPx(N ul,N uc,N ur,N ml,N mr,N dl,N dc,N dr,N thresh,N pmax,N wrap)
{
	const N top=avg(ul,ur),bottom=avg(dl,dr);
	const N v=absd(avg(uc,top),avg(dc,bottom));
	const N h=absd(avg(ml,avg(ul,dl)),avg(mr,avg(top,bottom)));
	const N sum=wrapSum(N(h+v),wrap);
	N e=(std::min)(pmax,N((std::min)(pmax,N(sum+sum))+sum));

	e=(std::min)(pmax,N(e+absd(h,v)));
	e=(std::min)(pmax,N((std::min)(pmax,N(e+e))+e));
	return (std::min)(e,thresh);
}

template<typename T>
void sobelOrigRowScalar(const T *u,const T *m,const T *d,T *dst,int x0,int x1,typename SampleTraits<T>::N thresh,
	typename SampleTraits<T>::N pmax,typename SampleTraits<T>::N wrap)
{
	for (int x=x0; x<x1; x++)
		dst[x]=static_cast<T>(sobelOrigPx(load(u,x-1),load(u,x),load(u,x+1),load(m,x-1),load(m,x+1),load(d,x-1),
			load(d,x),load(d,x+1),thresh,pmax,wrap));
}

// Radius 6 blur of a centre sample c and its six pairs of neighbours at distance 1..6 (p[k], q[k]).
template<typename N>
inline N blur6(N c,const N *p,const N *q)
{
	const N a12=avg(avg(p[0],q[0]),avg(p[1],q[1]));
	const N a34=avg(avg(p[2],q[2]),avg(p[3],q[3]));
	const N a56=avg(avg(p[4],q[4]),avg(p[5],q[5]));
	const N a012=avg(c,a12);
	const N a3456=avg(a34,a56);

	return avg(a012,avg(a012,a3456));
}

// Radius 2 blur: c, pairs at distance 1 (p1, q1) and 2 (p2, q2).
template<typename N>
inline N blur2(N c,N p1,N q1,N p2,N q2)
{
	N a=avg(avg(p2,q2),c);

	a=avg(a,c);
	return avg(a,avg(p1,q1));
}

template<typename T>
void blurH6RowScalar(const T *s,T *d,int x0,int x1)
{
	for (int x=x0; x<x1; x++)
	{
		typename SampleTraits<T>::N p[6],q[6];

		for (int k=0; k<6; k++)
		{
			p[k]=load(s,x-k-1);
			q[k]=load(s,x+k+1);
		}
		d[x]=static_cast<T>(blur6(load(s,x),p,q));
	}
}

// A whole row of the radius 6 blur (w>=12): the first six columns take all six neighbours from the right, the last
// six from the left (the edge formula of aWarpSharp2 for more than 8 bits).
template<typename T>
inline T blurH6Side(const T *s,int x,int dir)
{
	typename SampleTraits<T>::N p[6];

	for (int k=0; k<6; k++) p[k]=load(s,x+dir*(k+1));
	return static_cast<T>(blur6(load(s,x),p,p));
}

template<typename T>
void blurH6RowFull(const T *s,T *d,int w)
{
	for (int x=0; x<6; x++) d[x]=blurH6Side(s,x,1);
	blurH6RowScalar(s,d,6,w-6);
	for (int x=w-6; x<w; x++) d[x]=blurH6Side(s,x,-1);
}

// The same with the neighbours clamped to the row on both sides, for every column (what aWarpSharpMT does
// for 8 bits since the fix of the right border, and MarcFD's blur). Columns [x0,x1).
template<typename T>
void blurH6RowClampedPart(const T *s,T *d,int w,int x0,int x1)
{
	const int wm1=w-1;

	for (int x=x0; x<x1; x++)
	{
		typename SampleTraits<T>::N p[6],q[6];

		for (int k=0; k<6; k++)
		{
			p[k]=load(s,(std::max)(0,x-k-1));
			q[k]=load(s,(std::min)(wm1,x+k+1));
		}
		d[x]=static_cast<T>(blur6(load(s,x),p,q));
	}
}

template<typename T>
void blurH6RowClamped(const T *s,T *d,int w)
{
	blurH6RowClampedPart(s,d,w,0,w);
}

template<typename T>
void blurH2RowScalar(const T *s,T *d,int x0,int x1)
{
	for (int x=x0; x<x1; x++)
		d[x]=static_cast<T>(blur2(load(s,x),load(s,x-1),load(s,x+1),load(s,x-2),load(s,x+2)));
}

template<typename T>
void blurV6RowScalar(const T *const *rows,T *d,int x0,int x1)
{
	for (int x=x0; x<x1; x++)
	{
		typename SampleTraits<T>::N p[6],q[6];

		for (int k=0; k<6; k++)
		{
			p[k]=load(rows[5-k],x);
			q[k]=load(rows[7+k],x);
		}
		d[x]=static_cast<T>(blur6(load(rows[6],x),p,q));
	}
}

template<typename T>
void blurV2RowScalar(const T *const *rows,T *d,int x0,int x1)
{
	for (int x=x0; x<x1; x++)
		d[x]=static_cast<T>(blur2(load(rows[2],x),load(rows[1],x),load(rows[3],x),load(rows[0],x),load(rows[4],x)));
}

// ***************************************************************************************
// Warp
// ***************************************************************************************

// One output row of the warp. src is row 0 of the source plane (aWarp4: four times the size), eu/ec/ed the mask rows
// above, at and below y (clamped at the plane edges).
template<typename T>
struct WarpRow
{
	const T *src;
	ptrdiff_t src_stride;      // samples
	const T *eu,*ec,*ed;
	T *dst;
	int y,w,h;                 // output plane
	int depthH,depthV;         // SEt's warp: depth << (21-bits); MarcFD's warp: depth in its units
	float depthHf,depthVf;     // float: displacement in pixels per unit of mask difference (MarcFD's: the units)
	typename SampleTraits<T>::N pixel_max;
	int bits;                  // MarcFD's warp, integer samples

	WarpRow() : src(0),src_stride(0),eu(0),ec(0),ed(0),dst(0),y(0),w(0),h(0),depthH(0),depthV(0),depthHf(0.0f),
		depthVf(0.0f),pixel_max(0),bits(8) {}
};

// Warp of one integer sample: displacement from the mask gradient in 1/128 pixel (SEt's fixed point), bilinear
// interpolation with 7-bit weights. SMAGL=2 reads a source four times the size (aWarp4).
template<int SMAGL,typename T>
inline T warpPx(const WarpRow<T> &r,int x)
{
	const int w=r.w;
	const int left=r.ec[(x>0) ? (x-1):0];
	const int right=r.ec[(x<(w-1)) ? (x+1):(w-1)];
	int hd=((left-right)*r.depthH) >> 14;
	int vd=((static_cast<int>(r.eu[x])-static_cast<int>(r.ed[x]))*r.depthV) >> 14;

	vd=(std::max)((std::min)(vd,(r.h-1-r.y)*128-1),-r.y*128);

	int rh=(hd << SMAGL) & 127;
	const int rv=(vd << SMAGL) & 127;

	hd >>= (7-SMAGL);
	vd >>= (7-SMAGL);
	hd+=x << SMAGL;

	const int xmax=(w-1) << SMAGL;

	if (!((hd>=0) && (hd<xmax))) rh=0;
	hd=(std::max)((std::min)(hd,xmax),0);

	const T *s0=r.src+(static_cast<ptrdiff_t>(r.y << SMAGL)+vd)*r.src_stride+hd;
	// A plane of one row (source at the mask size): no row below, its weight is 0 there.
	const T *s1=((r.h << SMAGL)>1) ? (s0+r.src_stride):s0;
	// Without a fraction the right neighbour (past the row end at the right edge) is not read.
	const int t=(rh!=0) ? ((s0[0]*(128-rh)+s0[1]*rh+64) >> 7):s0[0];
	const int b=(rh!=0) ? ((s1[0]*(128-rh)+s1[1]*rh+64) >> 7):s1[0];
	const int v=(t*(128-rv)+b*rv+64) >> 7;

	return static_cast<T>((std::min)((std::max)(v,0),static_cast<int>(r.pixel_max)));
}

// Float warp: the same steps with exact fractions instead of 1/128 pixel.
template<int SMAGL>
inline float warpPxF(const WarpRow<float> &r,int x)
{
	const int w=r.w;
	const float smag=static_cast<float>(1 << SMAGL);
	const float left=r.ec[(x>0) ? (x-1):0];
	const float right=r.ec[(x<(w-1)) ? (x+1):(w-1)];
	const float hd=(left-right)*r.depthHf;
	float vd=(r.eu[x]-r.ed[x])*r.depthVf;

	vd=(std::max)((std::min)(vd,static_cast<float>(r.h-1-r.y)-1.0f/128.0f),-static_cast<float>(r.y));

	const float hp=(static_cast<float>(x)+hd)*smag;
	const float vp=vd*smag;
	const float xmax=static_cast<float>((w-1) << SMAGL);
	int ix;
	float fx;

	if ((hp>=0.0f) && (hp<xmax))
	{
		ix=static_cast<int>(std::floor(hp));
		fx=hp-static_cast<float>(ix);
	}
	else
	{
		ix=(hp<0.0f) ? 0:((w-1) << SMAGL);
		fx=0.0f;
	}

	const int iv=static_cast<int>(std::floor(vp));
	const float fy=vp-static_cast<float>(iv);
	const float *s0=r.src+(static_cast<ptrdiff_t>(r.y << SMAGL)+iv)*r.src_stride+ix;
	const float *s1=((r.h << SMAGL)>1) ? (s0+r.src_stride):s0;
	const float t=(fx!=0.0f) ? (s0[0]+(s0[1]-s0[0])*fx):s0[0];
	const float b=(fx!=0.0f) ? (s1[0]+(s1[1]-s1[0])*fx):s1[0];

	return t+(b-t)*fy;
}

template<int SMAGL,typename T>
inline void warpRowTag(const WarpRow<T> &r,int x0,int x1,FalseT)
{
	for (int x=x0; x<x1; x++) r.dst[x]=warpPx<SMAGL>(r,x);
}

template<int SMAGL,typename T>
inline void warpRowTag(const WarpRow<T> &r,int x0,int x1,TrueT)
{
	for (int x=x0; x<x1; x++) r.dst[x]=warpPxF<SMAGL>(r,x);
}

template<int SMAGL,typename T>
void warpRow(const WarpRow<T> &r,int x0,int x1)
{
	warpRowTag<SMAGL>(r,x0,x1,typename SampleTraits<T>::Tag());
}

// ***************************************************************************************
// MarcFD's original blurs and warp (row kernels)
// ***************************************************************************************

inline int div256Round(int v) { return (v+64)/256; }
inline float div256Round(float v) { return v/256.0f; }

inline int64_t floorDiv(int64_t x,int64_t d) { return (x>=0) ? (x/d):(-((-x+d-1)/d)); }

// Seven rows of the fast blur (bm=1, 2): q[0] centre, q[k] taps at distance k (average of the two sides, or
// all from one side at the top and the bottom of the plane).
template<typename N>
inline N blur7(const N *q)
{
	const N outer=avg(avg(q[6],q[5]),avg(q[4],q[3]));
	const N inner=avg(avg(q[2],q[1]),q[0]);

	return avg(avg(outer,inner),inner);
}

// Vertical step of the fast blur: up[k] and dn[k] are the rows y-k and y+k (clamped), mode 0: all taps from
// below, 2: all from above, 1: average of both.
template<typename T>
void marcV7Scalar(const T *const *up,const T *const *dn,int mode,T *d,int w)
{
	for (int x=0; x<w; x++)
	{
		typename SampleTraits<T>::N q[7];

		q[0]=load(dn[0],x);
		for (int k=1; k<=6; k++)
			q[k]=(mode==0) ? load(dn[k],x):((mode==2) ? load(up[k],x):avg(load(up[k],x),load(dn[k],x)));
		d[x]=static_cast<T>(blur7(q));
	}
}

// bm=0 (type 3) horizontal step of one row, neighbours clamped; columns [x0,x1).
template<typename T>
void marcH2Part(const T *r,T *o,int w,int x0,int x1)
{
	const int wm1=w-1;

	for (int x=x0; x<x1; x++)
	{
		const typename SampleTraits<T>::N c=load(r,x);
		const typename SampleTraits<T>::N l1=load(r,(std::max)(0,x-1)),r1=load(r,(std::min)(wm1,x+1));
		const typename SampleTraits<T>::N l2=load(r,(std::max)(0,x-2)),r2=load(r,(std::min)(wm1,x+2));

		o[x]=static_cast<T>(avg(avg(c,avg(l1,r1)),avg(l2,r2)));
	}
}

template<typename T>
void marcH2Scalar(const T *r,T *o,int w)
{
	marcH2Part(r,o,w,0,w);
}

// Vertical step of the same: rows y-2 (a), y-1 (b), y (c) and y+2 (e); the centre row stands in for y+1.
template<typename T>
void marcV2Scalar(const T *a,const T *b,const T *c,const T *e,T *o,int w)
{
	for (int x=0; x<w; x++)
		o[x]=static_cast<T>(avg(avg(load(c,x),avg(load(b,x),load(c,x))),avg(load(a,x),load(e,x))));
}

// One row of the HQ blur (bm=0 of the original, type 2): taps 1 4 10 1 on rows y-2, y-1, y, y+2, then 1 4 6 4 1
// across (the edge sample repeated twice), the result divided by 256. d may be c (in place), tmp has w+4 samples.
template<typename T>
void marcHQScalar(const T *a,const T *b,const T *c,const T *e,T *d,typename SampleTraits<T>::N *tmp,int w)
{
	typedef typename SampleTraits<T>::N N;
	N *row=tmp+2;

	for (int x=0; x<w; x++) row[x]=load(a,x)+4*load(b,x)+10*load(c,x)+load(e,x);
	row[-2]=row[-1]=row[0];
	row[w]=row[w+1]=row[w-1];
	for (int x=0; x<w; x++)
	{
		const N v=row[x-2]+4*row[x-1]+6*row[x]+4*row[x+1]+row[x+2];

		d[x]=static_cast<T>(div256Round(v));
	}
}

// MarcFD's warp of an integer sample: the steps of the original in 1/256 pixel from the gradient of the mask on the
// 8-bit scale (PMULHW and PADDSW of the original), source rows clamped to the plane. The mask gradient is taken
// from the row above the sample (eu) and the rows eu and ed (rows y-1 and y+1).
template<typename T>
inline T warpMPx(const WarpRow<T> &r,int x)
{
	const int w=r.w,h=r.h,wm1=w-1,y=r.y;
	const int gx=static_cast<int>(r.eu[(std::max)(0,x-1)])-static_cast<int>(r.eu[(std::min)(wm1,x+1)]);
	const int gy=static_cast<int>(r.eu[x])-static_cast<int>(r.ed[x]);
	const int64_t den=static_cast<int64_t>(65536) << (r.bits-8);
	const int dx=static_cast<int>((std::max<int64_t>)(-32768,(std::min<int64_t>)(32767,
		2*floorDiv(static_cast<int64_t>(gx)*128*r.depthH,den))));
	int dy=static_cast<int>((std::max<int64_t>)(-32768,(std::min<int64_t>)(32767,
		2*floorDiv(static_cast<int64_t>(gy)*128*r.depthV,den))));

	dy=(std::max)((std::max)(-y*256,-16384),(std::min)(dy,(std::min)((h-1-y)*256-1,16384)));

	const int ix=static_cast<int>(floorDiv(dx,256)),iy=static_cast<int>(floorDiv(dy,256));
	int sx=x+ix;
	const int sy=y+iy;
	int fx=dx-ix*256;
	const int fy=dy-iy*256;

	// The original could read outside a row. Use a defined edge extension.
	if ((sx<0) || (sx>=wm1))
	{
		sx=(std::max)(0,(std::min)(sx,wm1));
		fx=0;
	}

	const int sx1=(std::min)(sx+1,wm1);
	const T *a=r.src+static_cast<ptrdiff_t>((std::min)(sy,h-1))*r.src_stride;
	const T *b=r.src+static_cast<ptrdiff_t>((std::min)(sy+1,h-1))*r.src_stride;
	const int top=(a[sx]*(256-fx)+a[sx1]*fx+128)/256;
	const int bot=(b[sx]*(256-fx)+b[sx1]*fx+128)/256;

	return static_cast<T>((top*(256-fy)+bot*fy+128)/256);
}

// Float samples: the integer steps with exact fractions, 2*gx*255*128*depth/65536 in 1/256 pixel.
inline float warpMPxF(const WarpRow<float> &r,int x)
{
	const int w=r.w,h=r.h,wm1=w-1,y=r.y;
	const float gx=r.eu[(std::max)(0,x-1)]-r.eu[(std::min)(wm1,x+1)];
	const float gy=r.eu[x]-r.ed[x];
	const float dx=(std::max)(-32768.0f,(std::min)(32767.0f,gx*255.0f*r.depthHf/256.0f));
	float dy=(std::max)(-32768.0f,(std::min)(32767.0f,gy*255.0f*r.depthVf/256.0f));

	dy=(std::max)((std::max)(-static_cast<float>(y)*256.0f,-16384.0f),
		(std::min)(dy,(std::min)(static_cast<float>(h-1-y)*256.0f-1.0f,16384.0f)));

	const float sxf=static_cast<float>(x)+dx/256.0f,syf=static_cast<float>(y)+dy/256.0f;
	int sx=static_cast<int>(std::floor(sxf));
	const int sy=static_cast<int>(std::floor(syf));
	float fx=sxf-static_cast<float>(sx);
	const float fy=syf-static_cast<float>(sy);

	if ((sx<0) || (sx>=wm1))
	{
		sx=(std::max)(0,(std::min)(sx,wm1));
		fx=0.0f;
	}

	const int sx1=(std::min)(sx+1,wm1);
	const float *a=r.src+static_cast<ptrdiff_t>((std::min)(sy,h-1))*r.src_stride;
	const float *b=r.src+static_cast<ptrdiff_t>((std::min)(sy+1,h-1))*r.src_stride;
	const float top=a[sx]+(a[sx1]-a[sx])*fx;
	const float bot=b[sx]+(b[sx1]-b[sx])*fx;

	return top+(bot-top)*fy;
}

template<typename T>
inline void warpMRowTag(const WarpRow<T> &r,int x0,int x1,FalseT)
{
	for (int x=x0; x<x1; x++) r.dst[x]=warpMPx(r,x);
}

inline void warpMRowTag(const WarpRow<float> &r,int x0,int x1,TrueT)
{
	for (int x=x0; x<x1; x++) r.dst[x]=warpMPxF(r,x);
}

template<typename T>
void warpMRow(const WarpRow<T> &r,int x0,int x1)
{
	warpMRowTag(r,x0,x1,typename SampleTraits<T>::Tag());
}

// ***************************************************************************************
// Table of the row kernels of an instruction set
// ***************************************************************************************

// Columns [x0, x1) of one row. The kernels read one sample (sobel) or two (blur r2) left of x0 and right of x1 - 1,
// which the caller keeps inside the row; the radius 6 blur and the warp handle the whole row.
template<typename T>
struct KernelSet
{
	typedef typename SampleTraits<T>::N N;

	// Edge mask from the rows above, at and below.
	void (*sobel)(const T *up,const T *mid,const T *down,T *dst,int x0,int x1,N thresh,N pixel_max);
	// The same with MarcFD's formula (mask=1); wrap: 2^bits - 1 (integer), 256/255 (float).
	void (*sobelOrig)(const T *up,const T *mid,const T *down,T *dst,int x0,int x1,N thresh,N pixel_max,N wrap);
	// Horizontal blur: radius 6 for a whole row of at least 12 samples, radius 2 for the symmetric part [x0, x1).
	void (*blurH6)(const T *src,T *dst,int w);
	void (*blurH2)(const T *src,T *dst,int x0,int x1);
	// Vertical blur from 13 / 5 row pointers (rows[6] / rows[2] is the output row), columns [0, w).
	void (*blurV6)(const T *const *rows,T *dst,int w);
	void (*blurV2)(const T *const *rows,T *dst,int w);
	// Warp, source at the size of the mask (warp0) or four times the size (warp2), SEt's formulas.
	void (*warp0)(const WarpRow<T> &r,int x0,int x1);
	void (*warp2)(const WarpRow<T> &r,int x0,int x1);

	// MarcFD's blurs and warp. Whole rows, neighbours clamped at the borders.
	void (*marcH6)(const T *src,T *dst,int w);                                        // radius 6 (bm=2)
	void (*marcV7)(const T *const *up,const T *const *dn,int mode,T *dst,int w);      // vertical of the same
	void (*marcH2)(const T *src,T *dst,int w);                                        // bm=1 horizontal
	void (*marcV2)(const T *a,const T *b,const T *c,const T *e,T *dst,int w);         // bm=1 vertical
	void (*marcHQ)(const T *a,const T *b,const T *c,const T *e,T *dst,N *tmp,int w);  // bm=0, w+4 samples of tmp
	void (*marcWarp)(const WarpRow<T> &r,int x0,int x1);                              // wmode=1, interior rows
};

struct Kernels
{
	KernelSet<uint8_t> u8;
	KernelSet<uint16_t> u16;
	KernelSet<float> f32;

	template<typename T> const KernelSet<T> &get() const;
};

template<> inline const KernelSet<uint8_t> &Kernels::get<uint8_t>() const { return u8; }
template<> inline const KernelSet<uint16_t> &Kernels::get<uint16_t>() const { return u16; }
template<> inline const KernelSet<float> &Kernels::get<float>() const { return f32; }

const Kernels &kernelsC();
#if defined(_M_IX86) || defined(_M_X64) || defined(__i386__) || defined(__x86_64__)
#define AWX_X86 1
const Kernels &kernelsSSE41();
#endif

}
}


namespace awx
{
using namespace impl;

namespace
{

typedef SampleTraits<float> FloatTraits;

// ***************************************************************************************
// Planes
// ***************************************************************************************

template<typename T>
struct Plane
{
	T *p;
	ptrdiff_t stride;    // samples
	int w,h;

	Plane() : p(0),stride(0),w(0),h(0) {}
	T *row(int y) const { return p+static_cast<ptrdiff_t>(y)*stride; }
};

template<typename T>
struct CPlane
{
	const T *p;
	ptrdiff_t stride;    // samples
	int w,h;

	CPlane() : p(0),stride(0),w(0),h(0) {}
	CPlane(const Plane<T> &o) : p(o.p),stride(o.stride),w(o.w),h(o.h) {}
	const T *row(int y) const { return p+static_cast<ptrdiff_t>(y)*stride; }
};

// Scratch plane owned by one call.
template<typename T>
struct Buf
{
	std::vector<T> mem;
	Plane<T> plane;

	Buf(int w,int h)
	{
		const ptrdiff_t stride=(static_cast<ptrdiff_t>(w)+15) & ~static_cast<ptrdiff_t>(15);

		mem.assign(static_cast<size_t>(stride)*static_cast<size_t>((h>0) ? h:1)+64,T(0));
		plane.p=&mem[0];
		plane.stride=stride;
		plane.w=w;
		plane.h=h;
	}
};

template<typename T>
void copyPlane(const CPlane<T> &s,const Plane<T> &d)
{
	for (int y=0; y<d.h; y++) memcpy(d.row(y),s.row(y),static_cast<size_t>(d.w)*sizeof(T));
}

template<typename T>
void fillPlane(const Plane<T> &d,T v)
{
	for (int y=0; y<d.h; y++) std::fill(d.row(y),d.row(y)+d.w,v);
}

// ***************************************************************************************
// Sample scale
// ***************************************************************************************

// Integer samples: value on the 8-bit scale shifted to the bit depth; float: divided by 255.
inline int scale8(int v,int bits,FalseT) { return v << (bits-8); }
inline float scale8(int v,int,TrueT) { return static_cast<float>(v)/255.0f; }

template<typename T>
typename SampleTraits<T>::N scale8(int v,int bits) { return scale8(v,bits,typename SampleTraits<T>::Tag()); }

inline int pixelMax(int bits,FalseT) { return (1 << bits)-1; }
inline float pixelMax(int,TrueT) { return 1.0f; }

template<typename T>
typename SampleTraits<T>::N pixelMax(int bits) { return pixelMax(bits,typename SampleTraits<T>::Tag()); }

// MarcFD's gradient sum wraps around like PADDB: integer at 2^bits-1 (a mask), float at 256/255.
inline int origWrap(int bits,FalseT) { return (1 << bits)-1; }
inline float origWrap(int,TrueT) { return 256.0f/255.0f; }

template<typename T>
typename SampleTraits<T>::N origWrap(int bits) { return origWrap(bits,typename SampleTraits<T>::Tag()); }

inline int neutralChroma(int bits,FalseT) { return 128 << (bits-8); }
inline float neutralChroma(int,TrueT) { return 0.0f; }

template<typename T>
T neutralChroma(int bits) { return static_cast<T>(neutralChroma(bits,typename SampleTraits<T>::Tag())); }

// ***************************************************************************************
// Kernels in C
// ***************************************************************************************

template<typename T>
void blurV6C(const T *const *rows,T *d,int w) { blurV6RowScalar(rows,d,0,w); }

template<typename T>
void blurV2C(const T *const *rows,T *d,int w) { blurV2RowScalar(rows,d,0,w); }

template<typename T>
void marcH6C(const T *s,T *d,int w) { blurH6RowClamped(s,d,w); }

template<typename T>
KernelSet<T> kernelSetC()
{
	KernelSet<T> k;

	k.sobel=sobelRowScalar<T>;
	k.sobelOrig=sobelOrigRowScalar<T>;
	k.blurH6=blurH6RowFull<T>;
	k.blurH2=blurH2RowScalar<T>;
	k.blurV6=blurV6C<T>;
	k.blurV2=blurV2C<T>;
	k.warp0=warpRow<0,T>;
	k.warp2=warpRow<2,T>;
	k.marcH6=marcH6C<T>;
	k.marcV7=marcV7Scalar<T>;
	k.marcH2=marcH2Scalar<T>;
	k.marcV2=marcV2Scalar<T>;
	k.marcHQ=marcHQScalar<T>;
	k.marcWarp=warpMRow<T>;
	return k;
}

}

namespace
{

Kernels makeKernelsC()
{
	Kernels k;

	k.u8=kernelSetC<uint8_t>();
	k.u16=kernelSetC<uint16_t>();
	k.f32=kernelSetC<float>();
	return k;
}

// Built when the DLL is loaded (no lazy initialisation: the frames are processed by several threads).
const Kernels g_kernelsC=makeKernelsC();

}

namespace impl
{

const Kernels &kernelsC() { return g_kernelsC; }

}

namespace
{

// ***************************************************************************************
// MarcFD's original blurs and warp
// ***************************************************************************************

// ***************************************************************************************
// Jobs of the thread pool
// ***************************************************************************************

template<typename T> void runStage(int stage,const ExtJob &j);

template<typename T>
void jobSrc(ExtJob &j,const CPlane<T> &p) { j.src=p.p; j.src_stride=p.stride; }

template<typename T>
void jobEdge(ExtJob &j,const CPlane<T> &p) { j.edge=p.p; j.edge_stride=p.stride; }

template<typename T>
void jobDst(ExtJob &j,const Plane<T> &p) { j.dst=p.p; j.dst_stride=p.stride; j.w=p.w; j.h=p.h; }

// The stage on the rows [0,rows): by the threads of the pool if there is a dispatcher, else in this thread.
template<typename T>
void runJob(ExtDispatch *disp,int rows,int stage,const ExtJob &j)
{
	if ((disp!=0) && (rows>1)) disp->Run(FP_BASE+stage*4+SampleTraits<T>::sel,j,rows);
	else
	{
		ExtJob jj=j;

		jj.y0=0;
		jj.y1=rows;
		runStage<T>(stage,jj);
	}
}

template<typename T>
struct Marc
{
	typedef typename SampleTraits<T>::N N;
	int bits;
	const KernelSet<T> *k;

	ExtJob job() const { ExtJob j; j.bits=bits; j.kern=k; return j; }

	// bm=2 horizontal step (radius 6): rows [y0,y1)
	void blurH(const CPlane<T> &s,const Plane<T> &d,int y0,int y1) const
	{
		if (s.w<=0) return;
		for (int y=y0; y<y1; y++) k->marcH6(s.row(y),d.row(y),s.w);
	}

	// Rows 0..5 read six rows below, the last six six rows above (these win in planes of 7..11 rows), the rest both.
	void blurV(const CPlane<T> &s,const Plane<T> &d,int y0,int y1) const
	{
		const int w=s.w,h=s.h;

		for (int y=y0; y<y1; y++)
		{
			const int mode=((h>6) && (y>=(h-6))) ? 2:((y<6) ? 0:1);
			const T *up[7];
			const T *dn[7];

			for (int i=0; i<=6; i++)
			{
				up[i]=s.row((std::max)(0,(std::min)(h-1,y-i)));
				dn[i]=s.row((std::max)(0,(std::min)(h-1,y+i)));
			}
			k->marcV7(up,dn,mode,d.row(y),w);
		}
	}

	// bm=1 horizontal step: rows [y0,y1)
	void blurH2(const CPlane<T> &s,const Plane<T> &d,int y0,int y1) const
	{
		if (s.w<=0) return;
		for (int y=y0; y<y1; y++) k->marcH2(s.row(y),d.row(y),s.w);
	}

	// Rows 2..h-3; the centre row is read twice where the next row belongs (the original's MM3/MM4 load).
	void blurV2(const CPlane<T> &s,const Plane<T> &d,int y0,int y1) const
	{
		const int w=s.w,h=s.h;

		if (h<4) return;
		for (int y=(std::max)(2,y0); y<(std::min)(h-2,y1); y++)
			k->marcV2(s.row(y-2),s.row(y-1),s.row(y),s.row(y+2),d.row(y),w);
	}

	// One pass of the HQ blur (bm=0), in place and row by row: each row reads the rows above as already blurred.
	// Rows 0, 1, h-2, h-1 stay. It can't be split between threads.
	void blurHQ(const Plane<T> &m) const
	{
		const int w=m.w,h=m.h;

		if ((w<1) || (h<5)) return;

		std::vector<N> buf(static_cast<size_t>(w)+4);

		for (int y=2; y<(h-2); y++)
			k->marcHQ(m.row(y-2),m.row(y-1),m.row(y),m.row(y+2),m.row(y),&buf[0],w);
	}

	// Source rows clamped to the plane. Rows 0 and h-1 are copied. Rows [y0,y1).
	void warpRows(const CPlane<T> &s,const CPlane<T> &e,const Plane<T> &d,int depthH,int depthV,int y0,int y1) const
	{
		const int w=s.w,h=s.h;
		WarpRow<T> r;

		r.src=s.p;
		r.src_stride=s.stride;
		r.w=w;
		r.h=h;
		r.bits=bits;
		r.depthH=depthH;
		r.depthV=depthV;
		r.depthHf=static_cast<float>(depthH);
		r.depthVf=static_cast<float>(depthV);
		for (int y=y0; y<y1; y++)
		{
			T *o=d.row(y);

			if ((y==0) || (y==(h-1)))
			{
				memcpy(o,s.row(y),static_cast<size_t>(w)*sizeof(T));
				continue;
			}
			r.y=y;
			r.eu=e.row(y-1);
			r.ed=e.row(y+1);
			r.dst=o;
			k->marcWarp(r,0,w);
		}
	}
};

// bm: 0 HQ (type 2), 1 fast 3-pass (type 3), 2 fast 1-pass (type 4)
template<typename T>
void marcBlur(const Marc<T> &mc,const Plane<T> &m,const Plane<T> &t,int bm,int passes,ExtDispatch *par)
{
	const int h=m.h;

	for (int i=0; i<passes; i++)
	{
		if (bm==0)
		{
			mc.blurHQ(m);
		}
		else
		{
			const bool fast=(bm==2);
			ExtJob jh=mc.job(),jv=mc.job();

			jobSrc(jh,CPlane<T>(m));
			jobDst(jh,t);
			runJob<T>(par,h,fast ? StMarcH6:StMarcH2,jh);
			jobSrc(jv,CPlane<T>(t));
			jobDst(jv,m);
			runJob<T>(par,h,fast ? StMarcV7:StMarcV2,jv);
		}
	}
}

// ***************************************************************************************
// Operations on planes
// ***************************************************************************************

inline int mpeg2Round(int v,int shift) { return (v+(1 << (shift-1))) >> shift; }
inline float mpeg2Round(float v,int shift) { return v/static_cast<float>(1 << shift); }

template<typename T>
struct Ops
{
	typedef typename SampleTraits<T>::N N;
	int bits;
	int wmode;    // warp: 0 aWarpSharp2, 1 MarcFD's
	const KernelSet<T> *k;    // row kernels of the selected instruction set (C or SSE4.1)

	Marc<T> marc() const { Marc<T> o; o.bits=bits; o.k=k; return o; }
	ExtJob job() const { ExtJob j; j.bits=bits; j.kern=k; return j; }

	// Edge mask. Integer samples keep two quirks of the SSE2/AVX code, which works in 16-byte blocks: in rows 0 and 1
	// the first block takes the sample itself for the left neighbour in the row above and in the row, in the last two
	// rows the last block takes the sample itself for the right neighbour in the row below and in the row.
	// Columns 0 and w-1 repeat columns 1 and w-2, rows -1 and h repeat rows 0 and h-1.
	void sobelRows(const CPlane<T> &s,const Plane<T> &d,int thresh8,int y0,int y1) const
	{
		const int w=s.w,h=s.h;
		const N thr=scale8<T>(thresh8,bits),pmax=pixelMax<T>(bits);
		const bool quirks=!SampleTraits<T>::isFloat;
		const int block=16/static_cast<int>(sizeof(T));
		const int last_block=block*((w+block-1)/block-1);

		for (int y=y0; y<y1; y++)
		{
			const T *u=s.row((y>0) ? (y-1):0);
			const T *m=s.row(y);
			const T *dn=s.row((y<(h-1)) ? (y+1):(h-1));
			T *o=d.row(y);

			if (w<3)
			{
				for (int x=0; x<w; x++) o[x]=m[x];
				continue;
			}

			k->sobel(u,m,dn,o,1,w-1,thr,pmax);
			if (quirks && (y>=(h-2)))
			{
				for (int x=(std::max)(last_block,1); x<(w-1); x++)
					o[x]=static_cast<T>(sobelPx(load(u,x-1),load(u,x),load(u,x+1),load(m,x-1),load(m,x),load(dn,x-1),
						load(dn,x),load(dn,x),thr,pmax));
			}
			else
			{
				if (quirks && (y<2))
				{
					for (int x=1; x<(std::min)(block,w-1); x++)
						o[x]=static_cast<T>(sobelPx(load(u,x),load(u,x),load(u,x+1),load(m,x),load(m,x+1),load(dn,x-1),
							load(dn,x),load(dn,x+1),thr,pmax));
				}
			}
			o[0]=o[1];
			o[w-1]=o[w-2];
		}
	}

	// MarcFD's edge mask (mask=1, sobelOrigPx): every row and column, neighbours clamped at the borders.
	void sobelOrigRows(const CPlane<T> &s,const Plane<T> &d,int thresh8,int y0,int y1) const
	{
		const N thr=scale8<T>(thresh8,bits),pmax=pixelMax<T>(bits),wrap=origWrap<T>(bits);
		const int w=s.w,h=s.h;

		for (int y=y0; y<y1; y++)
		{
			const T *u=s.row((std::max)(0,y-1));
			const T *m=s.row(y);
			const T *dn=s.row((std::min)(h-1,y+1));
			T *o=d.row(y);

			if (w>=3) k->sobelOrig(u,m,dn,o,1,w-1,thr,pmax,wrap);
			for (int x=0; x<w; x++)
			{
				if ((w>=3) && (x>0) && (x<(w-1))) { x=w-2; continue; }   // columns 1..w-2 are done by the kernel

				const int l=(std::max)(0,x-1),r=(std::min)(w-1,x+1);

				o[x]=static_cast<T>(sobelOrigPx(load(u,l),load(u,x),load(u,r),load(m,l),load(m,r),load(dn,l),
					load(dn,x),load(dn,r),thr,pmax,wrap));
			}
		}
	}


	// mask 0: aWarpSharp2's edge mask, 1: MarcFD's.
	void mask(const CPlane<T> &s,const Plane<T> &d,int thresh8,int mask,ExtDispatch *par) const
	{
		ExtJob j=job();

		jobSrc(j,s);
		jobDst(j,d);
		j.thresh=thresh8;
		runJob<T>(par,s.h,(mask==1) ? StSobelOrig:StSobel,j);
	}

	// Radius 6 edge columns of the formula of the SSE2/AVX code for more than 8 bits: the first six take all
	// neighbours from the right, the last six from the left.
	static N blurH6Edge(const T *s,int x,int w)
	{
		N p[6],q[6];

		for (int k6=1; k6<=6; k6++)
		{
			int i=(x>=(w-6)) ? (x-k6):((x<6) ? (x+k6):-1);
			int l=i,r=i;

			if (i<0)
			{
				l=x-k6;
				r=x+k6;
			}
			l=(std::max)(0,(std::min)(l,w-1));
			r=(std::max)(0,(std::min)(r,w-1));
			p[k6-1]=load(s,l);
			q[k6-1]=load(s,r);
		}
		return blur6(load(s,x),p,q);
	}

	static N blurH2Clamped(const T *s,int x,int w)
	{
		const int wm1=w-1;

		return blur2(load(s,x),load(s,(std::max)(0,(std::min)(x-1,wm1))),load(s,(std::max)(0,(std::min)(x+1,wm1))),
			load(s,(std::max)(0,(std::min)(x-2,wm1))),load(s,(std::max)(0,(std::min)(x+2,wm1))));
	}

	// Horizontal blur step of one row.
	void blurRowH(const T *s,T *o,int w,int type) const
	{
		if (type==0)
		{
			if (bits==8)
			{
				k->marcH6(s,o,w);
			}
			else
			{
				if (w>=12) k->blurH6(s,o,w);
				else
				{
					for (int x=0; x<w; x++) o[x]=static_cast<T>(blurH6Edge(s,x,w));
				}
			}
		}
		else
		{
			if (w>=5)
			{
				for (int x=0; x<2; x++) o[x]=static_cast<T>(blurH2Clamped(s,x,w));
				k->blurH2(s,o,2,w-2);
				for (int x=w-2; x<w; x++) o[x]=static_cast<T>(blurH2Clamped(s,x,w));
			}
			else
			{
				for (int x=0; x<w; x++) o[x]=static_cast<T>(blurH2Clamped(s,x,w));
			}
		}
	}


	// Vertical blur step of row y; t is the result of the horizontal step.
	void blurRowV(const CPlane<T> &t,T *o,int y,int h,int w,int type) const
	{
		const T *rows[13];

		if (type==0)
		{
			// Rows 0..5 take their six neighbours from below, the last six rows (from row 6 on) from above.
			for (int k6=1; k6<=6; k6++)
			{
				int above,below;

				if (y<6) above=below=y+k6;
				else
				{
					if (y>=(h-6)) above=below=y-k6;
					else
					{
						above=y-k6;
						below=y+k6;
					}
				}
				rows[6-k6]=t.row((std::max)(0,(std::min)(above,h-1)));
				rows[6+k6]=t.row((std::max)(0,(std::min)(below,h-1)));
			}
			rows[6]=t.row(y);
			k->blurV6(rows,o,w);
		}
		else
		{
			rows[0]=t.row((y>1) ? (y-2):((y>0) ? (y-1):y));
			rows[1]=t.row((y>0) ? (y-1):y);
			rows[2]=t.row(y);
			rows[3]=t.row((y<(h-1)) ? (y+1):y);
			rows[4]=t.row((y<(h-2)) ? (y+2):((y<(h-1)) ? (y+1):y));
			k->blurV2(rows,o,w);
		}
	}

	// One pass in two sweeps over the plane: horizontal step m -> t, vertical step t -> m. on=false copies.
	void sweepH(const CPlane<T> &m,const Plane<T> &t,int type,bool on,int y0,int y1) const
	{
		const size_t bytes=static_cast<size_t>(m.w)*sizeof(T);

		for (int y=y0; y<y1; y++)
		{
			if (on) blurRowH(m.row(y),t.row(y),m.w,type);
			else memcpy(t.row(y),m.row(y),bytes);
		}
	}

	void sweepV(const CPlane<T> &t,const Plane<T> &m,int type,bool on,int y0,int y1) const
	{
		const size_t bytes=static_cast<size_t>(m.w)*sizeof(T);

		for (int y=y0; y<y1; y++)
		{
			if (on) blurRowV(t,m.row(y),y,m.h,m.w,type);
			else memcpy(m.row(y),t.row(y),bytes);
		}
	}

	void blurSweeps(const Plane<T> &m,const Plane<T> &t,int type,bool hz,bool vt,ExtDispatch *par) const
	{
		ExtJob jh=job(),jv=job();

		jobSrc(jh,CPlane<T>(m));
		jobDst(jh,t);
		jh.type=type;
		jh.flag=hz ? 1:0;
		runJob<T>(par,m.h,StBlurH,jh);
		jobSrc(jv,CPlane<T>(t));
		jobDst(jv,m);
		jv.type=type;
		jv.flag=vt ? 1:0;
		runJob<T>(par,m.h,StBlurV,jv);
	}

	// blur passes in both directions, then the passes of the larger of blurH/blurV in its direction only.
	// t: scratch plane of the size of m. type 2..4: MarcFD's blurs, each pass works in both directions
	// (blurH==blurV, checked by the Engine).
	void blur(const Plane<T> &m,const Plane<T> &t,int type,int blurH,int blurV,ExtDispatch *par) const
	{
		if (type>=2)
		{
			marcBlur(marc(),m,t,(type==2) ? 0:((type==3) ? 1:2),blurH,par);
			return;
		}

		const int both=(std::min)(blurH,blurV),rest=(std::max)(blurH,blurV)-both;
		const bool hz=blurH>both,vt=blurV>both;

		for (int i=0; i<both; i++) blurSweeps(m,t,type,true,true,par);
		for (int i=0; i<rest; i++) blurSweeps(m,t,type,hz,vt,par);
	}

	static N reduceH(const T *r,int x,int s)
	{
		return (s!=0) ? avg(reduceH(r,x,s-1),reduceH(r,x+(1 << (s-1)),s-1)):load(r,x);
	}

	static N reduceV(const CPlane<T> &p,int x,int y,int ssw,int s)
	{
		return (s!=0) ? avg(reduceV(p,x,y,ssw,s-1),reduceV(p,x,y+(1 << (s-1)),ssw,s-1)):reduceH(p.row(y),x,ssw);
	}

	// Luma mask to chroma size. 4:2:0 and 4:2:2 as aWarpSharpMT (MPEG-1: rounded pair averages, horizontal first;
	// MPEG-2: 1-2-1 horizontal filter, vertical sum for 4:2:0), 4:1:1 as aWarpSharpMT; other subsamplings
	// average pairs the same way.
	void guideRows(const CPlane<T> &y,const Plane<T> &c,int ssw,int ssh,bool mpeg2,int y0,int y1) const
	{
		for (int yy=y0; yy<y1; yy++)
		{
			T *o=c.row(yy);
			const T *a=y.row(yy << ssh);

			if (mpeg2 && (ssw==1) && (ssh<=1))
			{
				const T *b=y.row((yy << ssh)+ssh);
				N c2=(ssh!=0) ? (load(a,0)+load(b,0)):load(a,0);

				for (int x=0; x<c.w; x++)
				{
					const N c0=c2;
					const N c1=(ssh!=0) ? (load(a,2*x)+load(b,2*x)):load(a,2*x);

					c2=(ssh!=0) ? (load(a,2*x+1)+load(b,2*x+1)):load(a,2*x+1);
					o[x]=static_cast<T>(mpeg2Round(c0+c1+c1+c2,(ssh!=0) ? 3:2));
				}
			}
			else
			{
				if ((ssw==2) && (ssh==0))
				{
					if (mpeg2)
					{
						// Left edge, then 1 2 3 4 3 2 1 across
						if (c.w>0)
							o[0]=static_cast<T>(mpeg2Round(10*load(a,0)+3*load(a,1)+2*load(a,2)+load(a,3),4));
						for (int x=1; x<c.w; x++)
						{
							const int x4=x << 2;

							o[x]=static_cast<T>(mpeg2Round(load(a,x4-3)+2*load(a,x4-2)+3*load(a,x4-1)+4*load(a,x4)+
								3*load(a,x4+1)+2*load(a,x4+2)+load(a,x4+3),4));
						}
					}
					else
					{
						for (int x=0; x<c.w; x++)
						{
							const int x4=x << 2;

							o[x]=static_cast<T>(mpeg2Round(load(a,x4)+load(a,x4+1)+load(a,x4+2)+load(a,x4+3),2));
						}
					}
				}
				else
				{
					if ((ssw==1) && (ssh==1))
					{
						const T *b=y.row((yy << 1)+1);

						for (int x=0; x<c.w; x++)
							o[x]=static_cast<T>(avg(avg(load(a,2*x),load(a,2*x+1)),avg(load(b,2*x),load(b,2*x+1))));
					}
					else
					{
						if ((ssw==1) && (ssh==0))
						{
							for (int x=0; x<c.w; x++) o[x]=static_cast<T>(avg(load(a,2*x),load(a,2*x+1)));
						}
						else
						{
							for (int x=0; x<c.w; x++) o[x]=static_cast<T>(reduceV(y,x << ssw,yy << ssh,ssw,ssh));
						}
					}
				}
			}
		}
	}

	void guide(const CPlane<T> &y,const Plane<T> &c,int ssw,int ssh,bool mpeg2,ExtDispatch *par) const
	{
		ExtJob j=job();

		jobSrc(j,y);
		jobDst(j,c);
		j.ssw=ssw;
		j.ssh=ssh;
		j.mpeg2=mpeg2 ? 1:0;
		runJob<T>(par,c.h,StGuide,j);
	}

	// SEt's warp: rows [y0,y1) of a plane along a mask of its size; src is the plane itself (smagl 0) or four
	// times its size (smagl 2). depthH/depthV in the units of aWarpSharp2.
	void warpRows(const CPlane<T> &src,const CPlane<T> &e,const Plane<T> &d,int depthH,int depthV,int smagl,int y0,int y1) const
	{
		const int h=d.h;
		WarpRow<T> rr;

		rr.src=src.p;
		rr.src_stride=src.stride;
		rr.w=d.w;
		rr.h=h;
		rr.pixel_max=pixelMax<T>(bits);
		rr.depthHf=static_cast<float>(depthH);
		rr.depthVf=static_cast<float>(depthV);
		if (!SampleTraits<T>::isFloat)
		{
			rr.depthH=depthH*(1 << (21-bits));
			rr.depthV=depthV*(1 << (21-bits));
		}
		for (int y=y0; y<y1; y++)
		{
			rr.y=y;
			rr.eu=e.row((y>0) ? (y-1):0);
			rr.ec=e.row(y);
			rr.ed=e.row((y<(h-1)) ? (y+1):y);
			rr.dst=d.row(y);
			if (smagl!=0) k->warp2(rr,0,d.w);
			else k->warp0(rr,0,d.w);
		}
	}

	// Warp of a plane along a mask of its size; src is the plane itself (smagl 0) or four times its size (smagl 2).
	// wmode 1 (smagl 0 only): MarcFD's warp, depths in its units (aWarpSharp's depth*blurlevel*128).
	void warp(const CPlane<T> &src,const CPlane<T> &e,const Plane<T> &d,int depthH,int depthV,int smagl,
		ExtDispatch *par) const
	{
		ExtJob j=job();

		jobSrc(j,src);
		jobEdge(j,e);
		jobDst(j,d);
		j.depthH=depthH;
		j.depthV=depthV;
		j.smagl=smagl;
		runJob<T>(par,d.h,(wmode==1) ? StMarcWarp:StWarp,j);
	}

	// aWarp4 planes that are not cared for: every fourth sample of the large clip.
	static void pointSample(const CPlane<T> &s,const Plane<T> &d)
	{
		for (int y=0; y<d.h; y++)
		{
			const T *a=s.row(y*4);
			T *o=d.row(y);

			for (int x=0; x<d.w; x++) o[x]=a[x*4];
		}
	}
};


// Planes not cared for.
template<typename T>
void chromaFill(const Plane<T> *dst,int np,T neutral)
{
	for (int i=1; i<np; i++) fillPlane(dst[i],neutral);
}

template<typename T>
void chromaCopy(const CPlane<T> *src,const Plane<T> *dst,int np,bool point4)
{
	for (int i=1; i<np; i++)
	{
		if (point4) Ops<T>::pointSample(src[i],dst[i]);
		else copyPlane(src[i],dst[i]);
	}
}

// Blur of a plane in place, t is scratch (its size is the one of the plane).
template<typename T>
void blurPlane(const Ops<T> &ops,const Plane<T> &tmp,const Plane<T> &d,int type,int bh,int bv,ExtDispatch *par)
{
	Plane<T> t=tmp;

	t.w=d.w;
	t.h=d.h;
	ops.blur(d,t,type,bh,bv,par);
}


// Executes a stage on the band [j.y0,j.y1): the body of the cases of the thread pool.
template<typename T>
void runStage(int stage,const ExtJob &j)
{
	Ops<T> o;

	o.bits=j.bits;
	o.wmode=0;
	o.k=static_cast<const KernelSet<T> *>(j.kern);

	const Marc<T> mc=o.marc();
	CPlane<T> s,e;
	Plane<T> d;

	s.p=static_cast<const T *>(j.src);
	s.stride=j.src_stride;
	s.w=j.w;
	s.h=j.h;
	e.p=static_cast<const T *>(j.edge);
	e.stride=j.edge_stride;
	e.w=j.w;
	e.h=j.h;
	d.p=static_cast<T *>(j.dst);
	d.stride=j.dst_stride;
	d.w=j.w;
	d.h=j.h;

	switch (stage)
	{
		case StSobel : o.sobelRows(s,d,j.thresh,j.y0,j.y1); break;
		case StSobelOrig : o.sobelOrigRows(s,d,j.thresh,j.y0,j.y1); break;
		case StBlurH : o.sweepH(s,d,j.type,j.flag!=0,j.y0,j.y1); break;
		case StBlurV : o.sweepV(s,d,j.type,j.flag!=0,j.y0,j.y1); break;
		case StMarcH6 : mc.blurH(s,d,j.y0,j.y1); break;
		case StMarcV7 : mc.blurV(s,d,j.y0,j.y1); break;
		case StMarcH2 : mc.blurH2(s,d,j.y0,j.y1); break;
		case StMarcV2 : mc.blurV2(s,d,j.y0,j.y1); break;
		case StGuide : o.guideRows(s,d,j.ssw,j.ssh,j.mpeg2!=0,j.y0,j.y1); break;
		case StWarp : o.warpRows(s,e,d,j.depthH,j.depthV,j.smagl,j.y0,j.y1); break;
		case StMarcWarp : mc.warpRows(s,e,d,j.depthH,j.depthV,j.y0,j.y1); break;
		default : break;
	}
}

template<typename T>
CPlane<T> viewIn(const FrameView &f,int i,int w,int h)
{
	CPlane<T> p;

	p.p=reinterpret_cast<const T *>(f.data[i]);
	p.stride=f.stride[i]/static_cast<ptrdiff_t>(sizeof(T));
	p.w=w;
	p.h=h;
	return p;
}

template<typename T>
Plane<T> viewOut(const FrameOut &f,int i,int w,int h)
{
	Plane<T> p;

	p.p=reinterpret_cast<T *>(f.data[i]);
	p.stride=f.stride[i]/static_cast<ptrdiff_t>(sizeof(T));
	p.w=w;
	p.h=h;
	return p;
}

const char *kindName(Kind k)
{
	switch (k)
	{
		case KindWarpSharp2 : return "aWarpSharp2";
		case KindWarpSharp : return "aWarpSharp";
		case KindSobel : return "aSobel";
		case KindBlur : return "aBlur";
		case KindWarp : return "aWarp";
		case KindWarp4 : return "aWarp4";
	}
	return "aWarpSharp";
}

}


void ExtRunStage(int fp,const ExtJob &job)
{
	if (job.y1<=job.y0) return;

	switch (fp)
	{
		case FP_BASE+StSobel*4+0 : runStage<uint8_t>(StSobel,job); break;
		case FP_BASE+StSobel*4+1 : runStage<uint16_t>(StSobel,job); break;
		case FP_BASE+StSobel*4+2 : runStage<float>(StSobel,job); break;
		case FP_BASE+StSobelOrig*4+0 : runStage<uint8_t>(StSobelOrig,job); break;
		case FP_BASE+StSobelOrig*4+1 : runStage<uint16_t>(StSobelOrig,job); break;
		case FP_BASE+StSobelOrig*4+2 : runStage<float>(StSobelOrig,job); break;
		case FP_BASE+StBlurH*4+0 : runStage<uint8_t>(StBlurH,job); break;
		case FP_BASE+StBlurH*4+1 : runStage<uint16_t>(StBlurH,job); break;
		case FP_BASE+StBlurH*4+2 : runStage<float>(StBlurH,job); break;
		case FP_BASE+StBlurV*4+0 : runStage<uint8_t>(StBlurV,job); break;
		case FP_BASE+StBlurV*4+1 : runStage<uint16_t>(StBlurV,job); break;
		case FP_BASE+StBlurV*4+2 : runStage<float>(StBlurV,job); break;
		case FP_BASE+StMarcH6*4+0 : runStage<uint8_t>(StMarcH6,job); break;
		case FP_BASE+StMarcH6*4+1 : runStage<uint16_t>(StMarcH6,job); break;
		case FP_BASE+StMarcH6*4+2 : runStage<float>(StMarcH6,job); break;
		case FP_BASE+StMarcV7*4+0 : runStage<uint8_t>(StMarcV7,job); break;
		case FP_BASE+StMarcV7*4+1 : runStage<uint16_t>(StMarcV7,job); break;
		case FP_BASE+StMarcV7*4+2 : runStage<float>(StMarcV7,job); break;
		case FP_BASE+StMarcH2*4+0 : runStage<uint8_t>(StMarcH2,job); break;
		case FP_BASE+StMarcH2*4+1 : runStage<uint16_t>(StMarcH2,job); break;
		case FP_BASE+StMarcH2*4+2 : runStage<float>(StMarcH2,job); break;
		case FP_BASE+StMarcV2*4+0 : runStage<uint8_t>(StMarcV2,job); break;
		case FP_BASE+StMarcV2*4+1 : runStage<uint16_t>(StMarcV2,job); break;
		case FP_BASE+StMarcV2*4+2 : runStage<float>(StMarcV2,job); break;
		case FP_BASE+StGuide*4+0 : runStage<uint8_t>(StGuide,job); break;
		case FP_BASE+StGuide*4+1 : runStage<uint16_t>(StGuide,job); break;
		case FP_BASE+StGuide*4+2 : runStage<float>(StGuide,job); break;
		case FP_BASE+StWarp*4+0 : runStage<uint8_t>(StWarp,job); break;
		case FP_BASE+StWarp*4+1 : runStage<uint16_t>(StWarp,job); break;
		case FP_BASE+StWarp*4+2 : runStage<float>(StWarp,job); break;
		case FP_BASE+StMarcWarp*4+0 : runStage<uint8_t>(StMarcWarp,job); break;
		case FP_BASE+StMarcWarp*4+1 : runStage<uint16_t>(StMarcWarp,job); break;
		case FP_BASE+StMarcWarp*4+2 : runStage<float>(StMarcWarp,job); break;
		default : break;
	}
}


Engine::Engine(const Params &p,const Format &f) : p_(p),fmt_(f)
{
	const std::string name=kindName(p.kind);

	if (!(((f.bits>=8) && (f.bits<=16)) || (f.bits==32)))
		throw std::runtime_error(name+": unsupported bit depth");
	if (f.planes==1) p_.chroma=ChromaIgnore;
	if (!p.original)
	{
		if ((p.thresh<0) || (p.thresh>255)) throw std::runtime_error(name+": 'thresh' must be 0..255");
		if ((p.threshC<0) || (p.threshC>255)) throw std::runtime_error(name+": 'threshC' must be 0..255");
		if (p.blur<0) throw std::runtime_error(name+": 'blur' must be >=0");
		if (p.blurV<0) throw std::runtime_error(name+": 'blurV' must be >=0");
		if (p.blurC<0) throw std::runtime_error(name+": 'blurC' must be >=0");
		if (p.blurVC<0) throw std::runtime_error(name+": 'blurVC' must be >=0");
		if ((p.type<0) || (p.type>4)) throw std::runtime_error(name+": 'type' must be 0..4");
		if ((p.mask<0) || (p.mask>1)) throw std::runtime_error(name+": 'mask' must be 0,1");
		if ((p.wmode<0) || (p.wmode>1)) throw std::runtime_error(name+": 'wmode' must be 0,1");
		if ((p.type>=2) && ((p.blurV!=p.blur) || (p.blurVC!=p.blurC)))
			throw std::runtime_error(name+": type=2..4 blur in both directions in one pass: 'blurV' must be equal to 'blur' and 'blurVC' to 'blurC'");
		if ((p.depth<-128) || (p.depth>127)) throw std::runtime_error(name+": 'depth' must be -128..127");
		if ((p.depthC<-128) || (p.depthC>127)) throw std::runtime_error(name+": 'depthC' must be -128..127");
		if ((p.depthV<-128) || (p.depthV>127)) throw std::runtime_error(name+": 'depthV' must be -128..127");
		if ((p.depthVC<-128) || (p.depthVC>127)) throw std::runtime_error(name+": 'depthVC' must be -128..127");
		if ((p.chroma<0) || (p.chroma>6)) throw std::runtime_error(name+": 'chroma' must be 0..6");
	}
	if ((f.width<1) || (f.height<1)) throw std::runtime_error(name+": empty clip");
}


void Engine::Process(const FrameView &src,const FrameView &edge,const FrameOut &out,ExtDispatch *par) const
{
	if (fmt_.bits==32) Run<float>(src,edge,out,par);
	else
	{
		if (fmt_.bits>8) Run<uint16_t>(src,edge,out,par);
		else Run<uint8_t>(src,edge,out,par);
	}
}


template<typename T>
void Engine::Run(const FrameView &srcf,const FrameView &edgef,const FrameOut &outf,ExtDispatch *par) const
{
	const Params &p=p_;
	Ops<T> ops;

	ops.bits=fmt_.bits;
	ops.wmode=p.wmode;
#ifdef AWX_X86
	ops.k=p.sse41 ? &kernelsSSE41().template get<T>():&kernelsC().template get<T>();
#else
	ops.k=&kernelsC().template get<T>();
#endif

	const int np=fmt_.planes;
	const int ch=p.chroma;
	const int scale=(p.kind==KindWarp4) ? 4:1;
	CPlane<T> src[3],edg[3];
	Plane<T> dst[3];

	for (int i=0; i<np; i++)
	{
		const int w=fmt_.PlaneWidth(i),h=fmt_.PlaneHeight(i);

		src[i]=viewIn<T>(srcf,i,w*scale,h*scale);
		dst[i]=viewOut<T>(outf,i,w,h);
		if ((p.kind==KindWarp) || (p.kind==KindWarp4)) edg[i]=viewIn<T>(edgef,i,w,h);
	}

	// Warp depths; wmode=1 counts in the units of MarcFD's aWarpSharp: aWarpSharp2 depth*256, aWarpSharp's
	// depth*blurlevel*128 (original=true, chroma divided by the subsampling in each direction).
	int dH=p.depth,dV=p.depthV,dCH=p.depthC,dCV=p.depthVC;

	if (p.original)
	{
		dH=dV=(std::min)(p.origDepth,32767);
		dCH=(std::min)(p.origDepth >> fmt_.ssw,32767);
		dCV=(std::min)(p.origDepth >> fmt_.ssh,32767);
	}
	else
	{
		if (p.wmode==1)
		{
			dH*=256;
			dV*=256;
			dCH*=256;
			dCV*=256;
		}
	}

	const T neutral=neutralChroma<T>(fmt_.bits);


	switch (p.kind)
	{
		case KindSobel :
		{
			if (ch<5) ops.mask(src[0],dst[0],p.thresh,p.mask,par);
			else copyPlane(src[0],dst[0]);
			if (np==1) break;
			if (ch==ChromaZero) chromaFill(dst,np,neutral);
			else
			{
				if ((ch==ChromaIgnore) || (ch==ChromaCopy)) chromaCopy(src,dst,np,p.kind==KindWarp4);
				else
				{
					for (int i=1; i<np; i++) ops.mask(src[i],dst[i],p.threshC,p.mask,par);
				}
			}
			break;
		}
		case KindBlur :
		{
			Buf<T> tmp(fmt_.width,fmt_.height);

			for (int i=0; i<np; i++) copyPlane(src[i],dst[i]);

			if (ch<5) blurPlane(ops,tmp.plane,dst[0],p.type,p.blur,p.blurV,par);
			if (np==1) break;
			if (ch==ChromaZero) chromaFill(dst,np,neutral);
			else
			{
				if (ch>=ChromaProcess)
				{
					for (int i=1; i<np; i++) blurPlane(ops,tmp.plane,dst[i],p.type,p.blurC,p.blurVC,par);
				}
			}
			break;
		}
		case KindWarp :
		case KindWarp4 :
		{
			const int smagl=(p.kind==KindWarp4) ? 2:0;
			const bool w4=(p.kind==KindWarp4);

			if ((ch<5) && (w4 || (dH!=0) || (dV!=0))) ops.warp(src[0],edg[0],dst[0],dH,dV,smagl,par);
			else
			{
				if (w4) Ops<T>::pointSample(src[0],dst[0]);
				else copyPlane(src[0],dst[0]);
			}
			if (np==1) break;

			const bool cdepth=w4 || (dCH!=0) || (dCV!=0);

			if (ch==ChromaZero) chromaFill(dst,np,neutral);
			else
			{
				if ((ch==ChromaIgnore) || (ch==ChromaCopy) || !cdepth) chromaCopy(src,dst,np,p.kind==KindWarp4);
				else
				{
					if ((ch==ChromaProcess) || (ch==ChromaOnly))
					{
						for (int i=1; i<np; i++) ops.warp(src[i],edg[i],dst[i],dCH,dCV,smagl,par);
					}
					else
					{
						CPlane<T> guide=edg[0];
						Buf<T> g(dst[1].w,dst[1].h);

						if ((fmt_.ssw!=0) || (fmt_.ssh!=0))
						{
							ops.guide(edg[0],g.plane,fmt_.ssw,fmt_.ssh,p.mpeg2,par);
							guide=CPlane<T>(g.plane);
						}
						for (int i=1; i<np; i++) ops.warp(src[i],guide,dst[i],dCH,dCV,smagl,par);
					}
				}
			}
			break;
		}
		case KindWarpSharp2 :
		case KindWarpSharp :
		{
			// The output planes serve as blur scratch (the warp writes them afterwards), as in the original.
			Buf<T> maskY(fmt_.width,fmt_.height);

			if (ch!=ChromaOnly)
			{
				ops.mask(src[0],maskY.plane,p.thresh,p.mask,par);
				ops.blur(maskY.plane,dst[0],p.type,p.blur,p.blurV,par);
				if (p.origShow)
				{
					copyPlane(CPlane<T>(maskY.plane),dst[0]);
					for (int i=1; i<np; i++) copyPlane(src[i],dst[i]);
					break;
				}
				if ((ch!=ChromaGuideOnly) && ((dH!=0) || (dV!=0)))
					ops.warp(src[0],maskY.plane,dst[0],dH,dV,0,par);
				else copyPlane(src[0],dst[0]);
			}
			else copyPlane(src[0],dst[0]);
			if (np==1) break;

			const bool cdepth=(dCH!=0) || (dCV!=0);

			if (ch==ChromaZero) chromaFill(dst,np,neutral);
			else
			{
				if ((ch==ChromaIgnore) || (ch==ChromaCopy) || !cdepth) chromaCopy(src,dst,np,p.kind==KindWarp4);
				else
				{
					if ((ch==ChromaProcess) || (ch==ChromaOnly))
					{
						Buf<T> mc(dst[1].w,dst[1].h);

						for (int i=1; i<np; i++)
						{
							ops.mask(src[i],mc.plane,p.threshC,p.mask,par);
							ops.blur(mc.plane,dst[i],p.type,p.blurC,p.blurVC,par);
							ops.warp(src[i],mc.plane,dst[i],dCH,dCV,0,par);
						}
					}
					else
					{
						CPlane<T> guide=maskY.plane;
						Buf<T> g(dst[1].w,dst[1].h);

						if ((fmt_.ssw!=0) || (fmt_.ssh!=0))
						{
							ops.guide(maskY.plane,g.plane,fmt_.ssw,fmt_.ssh,p.mpeg2,par);
							guide=CPlane<T>(g.plane);
						}
						for (int i=1; i<np; i++) ops.warp(src[i],guide,dst[i],dCH,dCV,0,par);
					}
				}
			}
			break;
		}
	}
}

}


#ifdef AWX_X86

namespace awx
{
namespace impl
{

namespace
{

// ***************************************************************************************
// Lanes: one vector of samples of 8 bits, 16 bits or float
// ***************************************************************************************

struct L8
{
	typedef uint8_t T;
	typedef int S;
	typedef __m128i V;
	enum { N=16 };

	static V load(const T *p) { return _mm_loadu_si128(reinterpret_cast<const V *>(p)); }
	static void store(T *p,V v) { _mm_storeu_si128(reinterpret_cast<V *>(p),v); }
	static V set1(S x) { return _mm_set1_epi8(static_cast<char>(x)); }
	static V avg(V a,V b) { return _mm_avg_epu8(a,b); }
	static V absd(V a,V b) { return _mm_or_si128(_mm_subs_epu8(a,b),_mm_subs_epu8(b,a)); }
	static V adds(V a,V b,V pmax) { return _mm_min_epu8(_mm_adds_epu8(a,b),pmax); }
	static V vmin(V a,V b) { return _mm_min_epu8(a,b); }
	static V vmax(V a,V b) { return _mm_max_epu8(a,b); }
	static V wrapsum(V a,V b,V wrap) { return _mm_and_si128(_mm_add_epi8(a,b),wrap); }
};

struct L16
{
	typedef uint16_t T;
	typedef int S;
	typedef __m128i V;
	enum { N=8 };

	static V load(const T *p) { return _mm_loadu_si128(reinterpret_cast<const V *>(p)); }
	static void store(T *p,V v) { _mm_storeu_si128(reinterpret_cast<V *>(p),v); }
	static V set1(S x) { return _mm_set1_epi16(static_cast<short>(x)); }
	static V avg(V a,V b) { return _mm_avg_epu16(a,b); }
	static V absd(V a,V b) { return _mm_or_si128(_mm_subs_epu16(a,b),_mm_subs_epu16(b,a)); }
	static V adds(V a,V b,V pmax) { return _mm_min_epu16(_mm_adds_epu16(a,b),pmax); }
	static V vmin(V a,V b) { return _mm_min_epu16(a,b); }
	static V vmax(V a,V b) { return _mm_max_epu16(a,b); }
	static V wrapsum(V a,V b,V wrap) { return _mm_and_si128(_mm_add_epi16(a,b),wrap); }
};

struct LF
{
	typedef float T;
	typedef float S;
	typedef __m128 V;
	enum { N=4 };

	static V load(const T *p) { return _mm_loadu_ps(p); }
	static void store(T *p,V v) { _mm_storeu_ps(p,v); }
	static V set1(S x) { return _mm_set1_ps(x); }
	static V avg(V a,V b) { return _mm_mul_ps(_mm_add_ps(a,b),_mm_set1_ps(0.5f)); }
	static V absd(V a,V b) { return _mm_andnot_ps(_mm_set1_ps(-0.0f),_mm_sub_ps(a,b)); }
	static V adds(V a,V b,V pmax) { return _mm_min_ps(_mm_add_ps(a,b),pmax); }
	static V vmin(V a,V b) { return _mm_min_ps(a,b); }
	static V vmax(V a,V b) { return _mm_max_ps(a,b); }
	static V wrapsum(V a,V b,V wrap)
	{
		const V s=_mm_add_ps(a,b);

		return _mm_sub_ps(s,_mm_and_ps(_mm_cmpge_ps(s,wrap),wrap));
	}
};

// ***************************************************************************************
// SEt's edge mask, MarcFD's edge mask
// ***************************************************************************************

template<class L>
void sobelK(const typename L::T *u,const typename L::T *m,const typename L::T *d,typename L::T *dst,int x0,int x1,
	typename L::S thresh,typename L::S pmax)
{
	typedef typename L::V V;
	const V vt=L::set1(thresh),vp=L::set1(pmax);
	int x=x0;

	for (; x+L::N<=x1; x+=L::N)
	{
		const V ul=L::load(u+x-1),uc=L::load(u+x),ur=L::load(u+x+1);
		const V ml=L::load(m+x-1),mr=L::load(m+x+1);
		const V dl=L::load(d+x-1),dc=L::load(d+x),dr=L::load(d+x+1);
		const V v=L::absd(L::avg(uc,L::avg(ul,ur)),L::avg(dc,L::avg(dl,dr)));
		const V h=L::absd(L::avg(ml,L::avg(dl,ul)),L::avg(mr,L::avg(dr,ur)));
		V a=L::adds(v,h,vp);

		a=L::adds(a,L::vmax(h,v),vp);
		a=L::adds(L::adds(a,a,vp),a,vp);
		a=L::adds(a,a,vp);
		L::store(dst+x,L::vmin(a,vt));
	}
	sobelRowScalar(u,m,d,dst,x,x1,thresh,pmax);
}

template<class L>
void sobelOrigK(const typename L::T *u,const typename L::T *m,const typename L::T *d,typename L::T *dst,int x0,int x1,
	typename L::S thresh,typename L::S pmax,typename L::S wrap)
{
	typedef typename L::V V;
	const V vt=L::set1(thresh),vp=L::set1(pmax),vw=L::set1(wrap);
	int x=x0;

	for (; x+L::N<=x1; x+=L::N)
	{
		const V ul=L::load(u+x-1),uc=L::load(u+x),ur=L::load(u+x+1);
		const V ml=L::load(m+x-1),mr=L::load(m+x+1);
		const V dl=L::load(d+x-1),dc=L::load(d+x),dr=L::load(d+x+1);
		const V top=L::avg(ul,ur),bottom=L::avg(dl,dr);
		const V v=L::absd(L::avg(uc,top),L::avg(dc,bottom));
		const V h=L::absd(L::avg(ml,L::avg(ul,dl)),L::avg(mr,L::avg(top,bottom)));
		const V sum=L::wrapsum(h,v,vw);
		V e=L::adds(L::adds(sum,sum,vp),sum,vp);

		e=L::adds(e,L::absd(h,v),vp);
		e=L::adds(L::adds(e,e,vp),e,vp);
		L::store(dst+x,L::vmin(e,vt));
	}
	sobelOrigRowScalar(u,m,d,dst,x,x1,thresh,pmax,wrap);
}

// ***************************************************************************************
// Blurs
// ***************************************************************************************

template<class L>
inline typename L::V blur6V(const typename L::T *s,int x)
{
	typedef typename L::V V;
	V p[6],q[6];

	for (int k=0; k<6; k++)
	{
		p[k]=L::load(s+x-k-1);
		q[k]=L::load(s+x+k+1);
	}

	const V a12=L::avg(L::avg(p[0],q[0]),L::avg(p[1],q[1]));
	const V a34=L::avg(L::avg(p[2],q[2]),L::avg(p[3],q[3]));
	const V a56=L::avg(L::avg(p[4],q[4]),L::avg(p[5],q[5]));
	const V a012=L::avg(L::load(s+x),a12);
	const V a3456=L::avg(a34,a56);

	return L::avg(a012,L::avg(a012,a3456));
}

template<class L>
void blurH6K(const typename L::T *s,typename L::T *d,int w)
{
	int x;

	for (x=0; x<6; x++) d[x]=blurH6Side(s,x,1);
	for (x=6; x+L::N<=w-6; x+=L::N) L::store(d+x,blur6V<L>(s,x));
	blurH6RowScalar(s,d,x,w-6);
	for (x=w-6; x<w; x++) d[x]=blurH6Side(s,x,-1);
}

// MarcFD's: the neighbours clamped to the row at both ends.
template<class L>
void marcH6K(const typename L::T *s,typename L::T *d,int w)
{
	if (w<12)
	{
		blurH6RowClamped(s,d,w);
		return;
	}

	int x;

	blurH6RowClampedPart(s,d,w,0,6);
	for (x=6; x+L::N<=w-6; x+=L::N) L::store(d+x,blur6V<L>(s,x));
	blurH6RowScalar(s,d,x,w-6);
	blurH6RowClampedPart(s,d,w,w-6,w);
}

template<class L>
void blurH2K(const typename L::T *s,typename L::T *d,int x0,int x1)
{
	typedef typename L::V V;
	int x=x0;

	for (; x+L::N<=x1; x+=L::N)
	{
		const V c=L::load(s+x);
		V a=L::avg(L::avg(L::load(s+x-2),L::load(s+x+2)),c);

		a=L::avg(a,c);
		L::store(d+x,L::avg(a,L::avg(L::load(s+x-1),L::load(s+x+1))));
	}
	blurH2RowScalar(s,d,x,x1);
}

template<class L>
void blurV6K(const typename L::T *const *rows,typename L::T *d,int w)
{
	typedef typename L::V V;
	int x=0;

	for (; x+L::N<=w; x+=L::N)
	{
		V p[6],q[6];

		for (int k=0; k<6; k++)
		{
			p[k]=L::load(rows[5-k]+x);
			q[k]=L::load(rows[7+k]+x);
		}

		const V a12=L::avg(L::avg(p[0],q[0]),L::avg(p[1],q[1]));
		const V a34=L::avg(L::avg(p[2],q[2]),L::avg(p[3],q[3]));
		const V a56=L::avg(L::avg(p[4],q[4]),L::avg(p[5],q[5]));
		const V a012=L::avg(L::load(rows[6]+x),a12);
		const V a3456=L::avg(a34,a56);

		L::store(d+x,L::avg(a012,L::avg(a012,a3456)));
	}
	blurV6RowScalar(rows,d,x,w);
}

template<class L>
void blurV2K(const typename L::T *const *rows,typename L::T *d,int w)
{
	typedef typename L::V V;
	int x=0;

	for (; x+L::N<=w; x+=L::N)
	{
		const V c=L::load(rows[2]+x);
		V a=L::avg(L::avg(L::load(rows[0]+x),L::load(rows[4]+x)),c);

		a=L::avg(a,c);
		L::store(d+x,L::avg(a,L::avg(L::load(rows[1]+x),L::load(rows[3]+x))));
	}
	blurV2RowScalar(rows,d,x,w);
}

// MarcFD's fast blur, vertical step.
template<class L>
void marcV7K(const typename L::T *const *up,const typename L::T *const *dn,int mode,typename L::T *d,int w)
{
	typedef typename L::V V;
	int x=0;

	for (; x+L::N<=w; x+=L::N)
	{
		V q[7];

		q[0]=L::load(dn[0]+x);
		for (int k=1; k<=6; k++)
		{
			if (mode==0) q[k]=L::load(dn[k]+x);
			else if (mode==2) q[k]=L::load(up[k]+x);
			else q[k]=L::avg(L::load(up[k]+x),L::load(dn[k]+x));
		}

		const V outer=L::avg(L::avg(q[6],q[5]),L::avg(q[4],q[3]));
		const V inner=L::avg(L::avg(q[2],q[1]),q[0]);

		L::store(d+x,L::avg(L::avg(outer,inner),inner));
	}
	if (x<w)
	{
		// scalar tail, same formulas
		for (; x<w; x++)
		{
			typename SampleTraits<typename L::T>::N q[7];

			q[0]=load(dn[0],x);
			for (int k=1; k<=6; k++)
				q[k]=(mode==0) ? load(dn[k],x):((mode==2) ? load(up[k],x):avg(load(up[k],x),load(dn[k],x)));
			d[x]=static_cast<typename L::T>(blur7(q));
		}
	}
}

template<class L>
void marcH2K(const typename L::T *s,typename L::T *d,int w)
{
	typedef typename L::V V;

	if (w<8)
	{
		marcH2Part(s,d,w,0,w);
		return;
	}
	marcH2Part(s,d,w,0,2);

	int x=2;

	for (; x+L::N<=w-2; x+=L::N)
	{
		const V c=L::load(s+x);
		const V l=L::avg(L::load(s+x-1),L::load(s+x+1));

		L::store(d+x,L::avg(L::avg(c,l),L::avg(L::load(s+x-2),L::load(s+x+2))));
	}
	marcH2Part(s,d,w,x,w);
}

template<class L>
void marcV2K(const typename L::T *a,const typename L::T *b,const typename L::T *c,const typename L::T *e,
	typename L::T *d,int w)
{
	typedef typename L::V V;
	int x=0;

	for (; x+L::N<=w; x+=L::N)
	{
		const V vc=L::load(c+x);

		L::store(d+x,L::avg(L::avg(vc,L::avg(L::load(b+x),vc)),L::avg(L::load(a+x),L::load(e+x))));
	}
	for (; x<w; x++)
		d[x]=static_cast<typename L::T>(avg(avg(load(c,x),avg(load(b,x),load(c,x))),avg(load(a,x),load(e,x))));
}

// MarcFD's HQ blur (integer samples are widened to 32 bits in the intermediate row).
inline __m128i load4(const uint8_t *p)
{
	int t;

	memcpy(&t,p,4);
	return _mm_cvtepu8_epi32(_mm_cvtsi32_si128(t));
}

inline __m128i load4(const uint16_t *p)
{
	return _mm_cvtepu16_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p)));
}

inline void store4(uint8_t *p,__m128i v)
{
	const __m128i s=_mm_packus_epi16(_mm_packus_epi32(v,v),_mm_setzero_si128());
	const int t=_mm_cvtsi128_si32(s);

	memcpy(p,&t,4);
}

inline void store4(uint16_t *p,__m128i v)
{
	_mm_storel_epi64(reinterpret_cast<__m128i *>(p),_mm_packus_epi32(v,v));
}

template<typename T>
void marcHQI(const T *a,const T *b,const T *c,const T *e,T *d,int *tmp,int w)
{
	int *row=tmp+2;
	int x=0;

	for (; x+4<=w; x+=4)
	{
		__m128i s=_mm_add_epi32(load4(a+x),_mm_slli_epi32(load4(b+x),2));
		const __m128i vc=load4(c+x);

		s=_mm_add_epi32(s,_mm_add_epi32(_mm_slli_epi32(vc,3),_mm_slli_epi32(vc,1)));
		s=_mm_add_epi32(s,load4(e+x));
		_mm_storeu_si128(reinterpret_cast<__m128i *>(row+x),s);
	}
	for (; x<w; x++) row[x]=load(a,x)+4*load(b,x)+10*load(c,x)+load(e,x);
	row[-2]=row[-1]=row[0];
	row[w]=row[w+1]=row[w-1];
	for (x=0; x+4<=w; x+=4)
	{
		__m128i v=_mm_add_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(row+x-2)),
			_mm_slli_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(row+x-1)),2));

		v=_mm_add_epi32(v,_mm_add_epi32(_mm_slli_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(row+x)),2),
			_mm_slli_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(row+x)),1)));
		v=_mm_add_epi32(v,_mm_slli_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(row+x+1)),2));
		v=_mm_add_epi32(v,_mm_loadu_si128(reinterpret_cast<const __m128i *>(row+x+2)));
		store4(d+x,_mm_srli_epi32(_mm_add_epi32(v,_mm_set1_epi32(64)),8));
	}
	for (; x<w; x++)
	{
		const int v=row[x-2]+4*row[x-1]+6*row[x]+4*row[x+1]+row[x+2];

		d[x]=static_cast<T>(div256Round(v));
	}
}

void marcHQF(const float *a,const float *b,const float *c,const float *e,float *d,float *tmp,int w)
{
	float *row=tmp+2;
	const __m128 f4=_mm_set1_ps(4.0f),f10=_mm_set1_ps(10.0f),f6=_mm_set1_ps(6.0f);
	int x=0;

	for (; x+4<=w; x+=4)
	{
		__m128 s=_mm_add_ps(_mm_loadu_ps(a+x),_mm_mul_ps(f4,_mm_loadu_ps(b+x)));

		s=_mm_add_ps(s,_mm_mul_ps(f10,_mm_loadu_ps(c+x)));
		s=_mm_add_ps(s,_mm_loadu_ps(e+x));
		_mm_storeu_ps(row+x,s);
	}
	for (; x<w; x++) row[x]=a[x]+4*b[x]+10*c[x]+e[x];
	row[-2]=row[-1]=row[0];
	row[w]=row[w+1]=row[w-1];
	for (x=0; x+4<=w; x+=4)
	{
		__m128 v=_mm_add_ps(_mm_loadu_ps(row+x-2),_mm_mul_ps(f4,_mm_loadu_ps(row+x-1)));

		v=_mm_add_ps(v,_mm_mul_ps(f6,_mm_loadu_ps(row+x)));
		v=_mm_add_ps(v,_mm_mul_ps(f4,_mm_loadu_ps(row+x+1)));
		v=_mm_add_ps(v,_mm_loadu_ps(row+x+2));
		_mm_storeu_ps(d+x,_mm_mul_ps(v,_mm_set1_ps(1.0f/256.0f)));
	}
	for (; x<w; x++)
	{
		const float v=row[x-2]+4*row[x-1]+6*row[x]+4*row[x+1]+row[x+2];

		d[x]=v/256.0f;
	}
}

void marcHQ8(const uint8_t *a,const uint8_t *b,const uint8_t *c,const uint8_t *e,uint8_t *d,int *t,int w)
{
	marcHQI(a,b,c,e,d,t,w);
}

void marcHQ16(const uint16_t *a,const uint16_t *b,const uint16_t *c,const uint16_t *e,uint16_t *d,int *t,int w)
{
	marcHQI(a,b,c,e,d,t,w);
}

// ***************************************************************************************
// Warp, integer samples (four samples per step, 32-bit lanes, scalar gather of the sources)
// ***************************************************************************************

inline __m128i clampI(__m128i v,__m128i lo,__m128i hi) { return _mm_max_epi32(_mm_min_epi32(v,hi),lo); }

template<int SMAGL,typename T>
void warpSetI(const WarpRow<T> &r,int x0,int x1)
{
	const int w=r.w;
	const int xmax=(w-1) << SMAGL;
	const int xe=(std::min)(x1,w-1);
	const bool twoRows=((r.h << SMAGL)>1);
	const __m128i depthH=_mm_set1_epi32(r.depthH),depthV=_mm_set1_epi32(r.depthV);
	const __m128i vhi=_mm_set1_epi32((r.h-1-r.y)*128-1),vlo=_mm_set1_epi32(-r.y*128);
	const __m128i m127=_mm_set1_epi32(127),vxmax=_mm_set1_epi32(xmax),vm1=_mm_set1_epi32(-1);
	const __m128i vpmax=_mm_set1_epi32(static_cast<int>(r.pixel_max)),v64=_mm_set1_epi32(64),v128=_mm_set1_epi32(128);
	const __m128i lane=_mm_set_epi32(3 << SMAGL,2 << SMAGL,1 << SMAGL,0);
	const ptrdiff_t ybase=static_cast<ptrdiff_t>(r.y << SMAGL);
	int x=x0;

	for (; (x<x1) && (x<1); x++) r.dst[x]=warpPx<SMAGL>(r,x);
	for (; x+4<=xe; x+=4)
	{
		__m128i hd=_mm_srai_epi32(_mm_mullo_epi32(_mm_sub_epi32(load4(r.ec+x-1),load4(r.ec+x+1)),depthH),14);
		__m128i vd=_mm_srai_epi32(_mm_mullo_epi32(_mm_sub_epi32(load4(r.eu+x),load4(r.ed+x)),depthV),14);

		vd=clampI(vd,vlo,vhi);

		__m128i rh=_mm_and_si128(_mm_slli_epi32(hd,SMAGL),m127);
		const __m128i rv=_mm_and_si128(_mm_slli_epi32(vd,SMAGL),m127);

		hd=_mm_srai_epi32(hd,7-SMAGL);
		vd=_mm_srai_epi32(vd,7-SMAGL);
		hd=_mm_add_epi32(hd,_mm_add_epi32(_mm_set1_epi32(x << SMAGL),lane));
		rh=_mm_and_si128(rh,_mm_and_si128(_mm_cmpgt_epi32(hd,vm1),_mm_cmpgt_epi32(vxmax,hd)));
		hd=_mm_max_epi32(_mm_min_epi32(hd,vxmax),_mm_setzero_si128());

		int ah[4],av[4],arh[4],a0[4],a1[4],b0[4],b1[4];

		_mm_storeu_si128(reinterpret_cast<__m128i *>(ah),hd);
		_mm_storeu_si128(reinterpret_cast<__m128i *>(av),vd);
		_mm_storeu_si128(reinterpret_cast<__m128i *>(arh),rh);
		for (int i=0; i<4; i++)
		{
			const T *s0=r.src+(ybase+av[i])*r.src_stride+ah[i];
			const T *s1=twoRows ? (s0+r.src_stride):s0;
			const bool f=(arh[i]!=0);

			a0[i]=s0[0];
			a1[i]=f ? s0[1]:s0[0];
			b0[i]=s1[0];
			b1[i]=f ? s1[1]:s1[0];
		}

		const __m128i wl=_mm_sub_epi32(v128,rh);
		const __m128i t=_mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(_mm_mullo_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(a0)),wl),
			_mm_mullo_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(a1)),rh)),v64),7);
		const __m128i b=_mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(_mm_mullo_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b0)),wl),
			_mm_mullo_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b1)),rh)),v64),7);
		__m128i v=_mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(_mm_mullo_epi32(t,_mm_sub_epi32(v128,rv)),_mm_mullo_epi32(b,rv)),v64),7);

		v=_mm_min_epi32(_mm_max_epi32(v,_mm_setzero_si128()),vpmax);
		store4(r.dst+x,v);
	}
	for (; x<x1; x++) r.dst[x]=warpPx<SMAGL>(r,x);
}

template<int SMAGL>
void warpSetF(const WarpRow<float> &r,int x0,int x1)
{
	const int w=r.w;
	const int xmaxi=(w-1) << SMAGL;
	const int xe=(std::min)(x1,w-1);
	const bool twoRows=((r.h << SMAGL)>1);
	const __m128 smag=_mm_set1_ps(static_cast<float>(1 << SMAGL));
	const __m128 depthH=_mm_set1_ps(r.depthHf),depthV=_mm_set1_ps(r.depthVf);
	const __m128 vhi=_mm_set1_ps(static_cast<float>(r.h-1-r.y)-1.0f/128.0f),vlo=_mm_set1_ps(-static_cast<float>(r.y));
	const __m128 vxmax=_mm_set1_ps(static_cast<float>(xmaxi)),zero=_mm_setzero_ps();
	const __m128 lane=_mm_set_ps(3.0f,2.0f,1.0f,0.0f);
	const __m128i ixmax=_mm_set1_epi32(xmaxi);
	const ptrdiff_t ybase=static_cast<ptrdiff_t>(r.y << SMAGL);
	int x=x0;

	for (; (x<x1) && (x<1); x++) r.dst[x]=warpPxF<SMAGL>(r,x);
	for (; x+4<=xe; x+=4)
	{
		const __m128 hd=_mm_mul_ps(_mm_sub_ps(_mm_loadu_ps(r.ec+x-1),_mm_loadu_ps(r.ec+x+1)),depthH);
		__m128 vd=_mm_mul_ps(_mm_sub_ps(_mm_loadu_ps(r.eu+x),_mm_loadu_ps(r.ed+x)),depthV);

		vd=_mm_max_ps(_mm_min_ps(vd,vhi),vlo);

		const __m128 hp=_mm_mul_ps(_mm_add_ps(_mm_add_ps(_mm_set1_ps(static_cast<float>(x)),lane),hd),smag);
		const __m128 vp=_mm_mul_ps(vd,smag);
		const __m128 inr=_mm_and_ps(_mm_cmpge_ps(hp,zero),_mm_cmplt_ps(hp,vxmax));
		const __m128 fl=_mm_floor_ps(hp);
		const __m128i outv=_mm_blendv_epi8(ixmax,_mm_setzero_si128(),_mm_castps_si128(_mm_cmplt_ps(hp,zero)));
		const __m128i ix=_mm_blendv_epi8(outv,_mm_cvttps_epi32(fl),_mm_castps_si128(inr));
		const __m128 fx=_mm_and_ps(_mm_sub_ps(hp,fl),inr);
		const __m128 flv=_mm_floor_ps(vp);
		const __m128i iv=_mm_cvttps_epi32(flv);
		const __m128 fy=_mm_sub_ps(vp,flv);
		int aix[4],aiv[4];
		float afx[4],a0[4],a1[4],b0[4],b1[4];

		_mm_storeu_si128(reinterpret_cast<__m128i *>(aix),ix);
		_mm_storeu_si128(reinterpret_cast<__m128i *>(aiv),iv);
		_mm_storeu_ps(afx,fx);
		for (int i=0; i<4; i++)
		{
			const float *s0=r.src+(ybase+aiv[i])*r.src_stride+aix[i];
			const float *s1=twoRows ? (s0+r.src_stride):s0;
			const bool f=(afx[i]!=0.0f);

			a0[i]=s0[0];
			a1[i]=f ? s0[1]:s0[0];
			b0[i]=s1[0];
			b1[i]=f ? s1[1]:s1[0];
		}

		const __m128 va0=_mm_loadu_ps(a0),vb0=_mm_loadu_ps(b0);
		const __m128 t=_mm_add_ps(va0,_mm_mul_ps(_mm_sub_ps(_mm_loadu_ps(a1),va0),fx));
		const __m128 b=_mm_add_ps(vb0,_mm_mul_ps(_mm_sub_ps(_mm_loadu_ps(b1),vb0),fx));

		_mm_storeu_ps(r.dst+x,_mm_add_ps(t,_mm_mul_ps(_mm_sub_ps(b,t),fy)));
	}
	for (; x<x1; x++) r.dst[x]=warpPxF<SMAGL>(r,x);
}

// ***************************************************************************************
// MarcFD's warp
// ***************************************************************************************

template<typename T>
void marcWarpI(const WarpRow<T> &r,int x0,int x1)
{
	const int w=r.w,h=r.h,wm1=w-1,y=r.y,bits=r.bits;
	const double pm=static_cast<double>((1 << bits)-1);
	int x=x0;

	// the product gradient * depth must fit in 32 bits, else the scalar kernel (64-bit) does the row
	if ((std::fabs(static_cast<double>(r.depthH))*pm>=2147483647.0) || (std::fabs(static_cast<double>(r.depthV))*pm>=2147483647.0))
	{
		warpMRow(r,x0,x1);
		return;
	}

	const int xe=(std::min)(x1,wm1);
	const __m128i depthH=_mm_set1_epi32(r.depthH),depthV=_mm_set1_epi32(r.depthV);
	const __m128i vlo=_mm_set1_epi32((std::max)(-y*256,-16384)),vhi=_mm_set1_epi32((std::min)((h-1-y)*256-1,16384));
	const __m128i dlo=_mm_set1_epi32(-32768),dhi=_mm_set1_epi32(32767);
	const __m128i m255=_mm_set1_epi32(255),v256=_mm_set1_epi32(256),v128=_mm_set1_epi32(128);
	const __m128i vwm1=_mm_set1_epi32(wm1),vwm2=_mm_set1_epi32(wm1-1),vhm1=_mm_set1_epi32(h-1),zero=_mm_setzero_si128();
	const __m128i lane=_mm_set_epi32(3,2,1,0),one=_mm_set1_epi32(1);
	const __m128i vy=_mm_set1_epi32(y);

	for (; (x<x1) && (x<1); x++) r.dst[x]=warpMPx(r,x);
	for (; x+4<=xe; x+=4)
	{
		const __m128i gx=_mm_sub_epi32(load4(r.eu+x-1),load4(r.eu+x+1));
		const __m128i gy=_mm_sub_epi32(load4(r.eu+x),load4(r.ed+x));
		__m128i dx=_mm_slli_epi32(_mm_srai_epi32(_mm_mullo_epi32(gx,depthH),bits+1),1);
		__m128i dy=_mm_slli_epi32(_mm_srai_epi32(_mm_mullo_epi32(gy,depthV),bits+1),1);

		dx=clampI(dx,dlo,dhi);
		dy=clampI(dy,dlo,dhi);
		dy=_mm_max_epi32(vlo,_mm_min_epi32(dy,vhi));

		const __m128i ix=_mm_srai_epi32(dx,8),iy=_mm_srai_epi32(dy,8);
		__m128i fx=_mm_and_si128(dx,m255);
		const __m128i fy=_mm_and_si128(dy,m255);
		const __m128i sx=_mm_add_epi32(_mm_add_epi32(_mm_set1_epi32(x),lane),ix);
		const __m128i bad=_mm_or_si128(_mm_cmplt_epi32(sx,zero),_mm_cmpgt_epi32(sx,vwm2));
		const __m128i sxc=_mm_max_epi32(_mm_min_epi32(sx,vwm1),zero);
		const __m128i sx1=_mm_min_epi32(_mm_add_epi32(sxc,one),vwm1);
		const __m128i sy=_mm_add_epi32(vy,iy);
		const __m128i sya=_mm_min_epi32(sy,vhm1),syb=_mm_min_epi32(_mm_add_epi32(sy,one),vhm1);
		int asx[4],asx1[4],asya[4],asyb[4],a0[4],a1[4],b0[4],b1[4];

		fx=_mm_andnot_si128(bad,fx);
		_mm_storeu_si128(reinterpret_cast<__m128i *>(asx),sxc);
		_mm_storeu_si128(reinterpret_cast<__m128i *>(asx1),sx1);
		_mm_storeu_si128(reinterpret_cast<__m128i *>(asya),sya);
		_mm_storeu_si128(reinterpret_cast<__m128i *>(asyb),syb);
		for (int i=0; i<4; i++)
		{
			const T *a=r.src+static_cast<ptrdiff_t>(asya[i])*r.src_stride;
			const T *b=r.src+static_cast<ptrdiff_t>(asyb[i])*r.src_stride;

			a0[i]=a[asx[i]];
			a1[i]=a[asx1[i]];
			b0[i]=b[asx[i]];
			b1[i]=b[asx1[i]];
		}

		const __m128i wl=_mm_sub_epi32(v256,fx);
		const __m128i top=_mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(_mm_mullo_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(a0)),wl),
			_mm_mullo_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(a1)),fx)),v128),8);
		const __m128i bot=_mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(_mm_mullo_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b0)),wl),
			_mm_mullo_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b1)),fx)),v128),8);
		const __m128i v=_mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(_mm_mullo_epi32(top,_mm_sub_epi32(v256,fy)),
			_mm_mullo_epi32(bot,fy)),v128),8);

		store4(r.dst+x,v);
	}
	for (; x<x1; x++) r.dst[x]=warpMPx(r,x);
}

void marcWarpF(const WarpRow<float> &r,int x0,int x1)
{
	const int w=r.w,h=r.h,wm1=w-1,y=r.y;
	const int xe=(std::min)(x1,wm1);
	const __m128 depthH=_mm_set1_ps(r.depthHf),depthV=_mm_set1_ps(r.depthVf);
	const __m128 f255=_mm_set1_ps(255.0f),inv256=_mm_set1_ps(1.0f/256.0f);
	const __m128 dlo=_mm_set1_ps(-32768.0f),dhi=_mm_set1_ps(32767.0f);
	const __m128 vlo=_mm_set1_ps((std::max)(-static_cast<float>(y)*256.0f,-16384.0f));
	const __m128 vhi=_mm_set1_ps((std::min)(static_cast<float>(h-1-y)*256.0f-1.0f,16384.0f));
	const __m128 lane=_mm_set_ps(3.0f,2.0f,1.0f,0.0f);
	const __m128i vwm1=_mm_set1_epi32(wm1),vwm2=_mm_set1_epi32(wm1-1),vhm1=_mm_set1_epi32(h-1),zero=_mm_setzero_si128();
	const __m128i one=_mm_set1_epi32(1);
	int x=x0;

	for (; (x<x1) && (x<1); x++) r.dst[x]=warpMPxF(r,x);
	for (; x+4<=xe; x+=4)
	{
		const __m128 gx=_mm_sub_ps(_mm_loadu_ps(r.eu+x-1),_mm_loadu_ps(r.eu+x+1));
		const __m128 gy=_mm_sub_ps(_mm_loadu_ps(r.eu+x),_mm_loadu_ps(r.ed+x));
		__m128 dx=_mm_mul_ps(_mm_mul_ps(_mm_mul_ps(gx,f255),depthH),inv256);
		__m128 dy=_mm_mul_ps(_mm_mul_ps(_mm_mul_ps(gy,f255),depthV),inv256);

		dx=_mm_max_ps(dlo,_mm_min_ps(dhi,dx));
		dy=_mm_max_ps(dlo,_mm_min_ps(dhi,dy));
		dy=_mm_max_ps(vlo,_mm_min_ps(dy,vhi));

		const __m128 sxf=_mm_add_ps(_mm_add_ps(_mm_set1_ps(static_cast<float>(x)),lane),_mm_mul_ps(dx,inv256));
		const __m128 syf=_mm_add_ps(_mm_set1_ps(static_cast<float>(y)),_mm_mul_ps(dy,inv256));
		const __m128 sfl=_mm_floor_ps(sxf),yfl=_mm_floor_ps(syf);
		const __m128i sx=_mm_cvttps_epi32(sfl),sy=_mm_cvttps_epi32(yfl);
		__m128 fx=_mm_sub_ps(sxf,sfl);
		const __m128 fy=_mm_sub_ps(syf,yfl);
		const __m128i bad=_mm_or_si128(_mm_cmplt_epi32(sx,zero),_mm_cmpgt_epi32(sx,vwm2));
		const __m128i sxc=_mm_max_epi32(_mm_min_epi32(sx,vwm1),zero);
		const __m128i sx1=_mm_min_epi32(_mm_add_epi32(sxc,one),vwm1);
		const __m128i sya=_mm_min_epi32(sy,vhm1),syb=_mm_min_epi32(_mm_add_epi32(sy,one),vhm1);
		int asx[4],asx1[4],asya[4],asyb[4];
		float a0[4],a1[4],b0[4],b1[4];

		fx=_mm_andnot_ps(_mm_castsi128_ps(bad),fx);
		_mm_storeu_si128(reinterpret_cast<__m128i *>(asx),sxc);
		_mm_storeu_si128(reinterpret_cast<__m128i *>(asx1),sx1);
		_mm_storeu_si128(reinterpret_cast<__m128i *>(asya),sya);
		_mm_storeu_si128(reinterpret_cast<__m128i *>(asyb),syb);
		for (int i=0; i<4; i++)
		{
			const float *a=r.src+static_cast<ptrdiff_t>(asya[i])*r.src_stride;
			const float *b=r.src+static_cast<ptrdiff_t>(asyb[i])*r.src_stride;

			a0[i]=a[asx[i]];
			a1[i]=a[asx1[i]];
			b0[i]=b[asx[i]];
			b1[i]=b[asx1[i]];
		}

		const __m128 va0=_mm_loadu_ps(a0),vb0=_mm_loadu_ps(b0);
		const __m128 top=_mm_add_ps(va0,_mm_mul_ps(_mm_sub_ps(_mm_loadu_ps(a1),va0),fx));
		const __m128 bot=_mm_add_ps(vb0,_mm_mul_ps(_mm_sub_ps(_mm_loadu_ps(b1),vb0),fx));

		_mm_storeu_ps(r.dst+x,_mm_add_ps(top,_mm_mul_ps(_mm_sub_ps(bot,top),fy)));
	}
	for (; x<x1; x++) r.dst[x]=warpMPxF(r,x);
}

// ***************************************************************************************
// Tables
// ***************************************************************************************

template<class L,typename T>
KernelSet<T> baseSet()
{
	KernelSet<T> k;

	k.sobel=sobelK<L>;
	k.sobelOrig=sobelOrigK<L>;
	k.blurH6=blurH6K<L>;
	k.blurH2=blurH2K<L>;
	k.blurV6=blurV6K<L>;
	k.blurV2=blurV2K<L>;
	k.marcH6=marcH6K<L>;
	k.marcV7=marcV7K<L>;
	k.marcH2=marcH2K<L>;
	k.marcV2=marcV2K<L>;
	return k;
}

Kernels makeKernelsSSE41()
{
	Kernels k;

	k.u8=baseSet<L8,uint8_t>();
	k.u8.warp0=warpSetI<0,uint8_t>;
	k.u8.warp2=warpSetI<2,uint8_t>;
	k.u8.marcHQ=marcHQ8;
	k.u8.marcWarp=marcWarpI<uint8_t>;
	k.u16=baseSet<L16,uint16_t>();
	k.u16.warp0=warpSetI<0,uint16_t>;
	k.u16.warp2=warpSetI<2,uint16_t>;
	k.u16.marcHQ=marcHQ16;
	k.u16.marcWarp=marcWarpI<uint16_t>;
	k.f32=baseSet<LF,float>();
	k.f32.warp0=warpSetF<0>;
	k.f32.warp2=warpSetF<2>;
	k.f32.marcHQ=marcHQF;
	k.f32.marcWarp=marcWarpF;
	return k;
}

// Built when the DLL is loaded: the frames are processed by several threads.
const Kernels g_kernelsSSE41=makeKernelsSSE41();

}

const Kernels &kernelsSSE41() { return g_kernelsSSE41; }

}
}

#endif
// AWX_CPP_END


// **********************************************************************************************************
// Frames of the new functions: 32 bits float, mask, wmode, type 2..4 (MarcFD's blurs) and original=true.
// Here the engine of the section above is connected to the frames and to the thread pool.
// **********************************************************************************************************

// Runs the bands of rows of the engine on the threads of the pool (f_process=200).
class ExtPool : public awx::ExtDispatch
{
public:
	ExtPool(uint32_t _UserId,int8_t _idxPool,uint8_t _threads_number,Public_MT_Data_Thread *_th,MT_Data_Info_WarpSharp *_dt) :
		UserId(_UserId),idxPool(_idxPool),threads_number(_threads_number),th(_th),dt(_dt) {}

	// The stage fp (f_process) is done on bands of rows by the threads of the pool, like the other functions.
	virtual void Run(int fp,const awx::ExtJob &job,int rows)
	{
		if ((threads_number<2) || (rows<2*(int)threads_number))
		{
			awx::ExtJob j=job;

			j.y0=0;
			j.y1=rows;
			awx::ExtRunStage(fp,j);
			return;
		}

		for(uint8_t i=0; i<threads_number; i++)
		{
			dt[i].ext=job;
			dt[i].ext.y0=(int32_t)(((int64_t)rows*i)/threads_number);
			dt[i].ext.y1=(int32_t)(((int64_t)rows*(i+1))/threads_number);
			th[i].f_process=(uint8_t)fp;
		}
		if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);
		for(uint8_t i=0; i<threads_number; i++)
			th[i].f_process=0;
	}

private:
	uint32_t UserId;
	int8_t idxPool;
	uint8_t threads_number;
	Public_MT_Data_Thread *th;
	MT_Data_Info_WarpSharp *dt;
};


// Builds the frame with the engine. edge: second clip frame of aWarp/aWarp4, srcmul: 4 for aWarp4 (source 4 times bigger).
static PVideoFrame Ext_ProcessFrame(const char *name,const awx::Engine *engine,const VideoInfo &vi,int srcmul,
	bool has_at_least_v8,bool grey,bool isAlphaChannel,PVideoFrame &src,PVideoFrame *edge,
	Public_MT_Data_Thread *MT_Thread,MT_Data_Info_WarpSharp *MT_Data,uint8_t threads_number,uint32_t UserId,bool sleep,
	IScriptEnvironment *env)
{
	PVideoFrame dst = (has_at_least_v8)?env->NewVideoFrameP(vi,&src):env->NewVideoFrame(vi,64);

	static const int planes[3]={PLANAR_Y,PLANAR_U,PLANAR_V};
	const int np=grey ? 1:3;

	awx::FrameView sv,ev;
	awx::FrameOut ov;

	for(int i=0; i<np; i++)
	{
		sv.data[i]=src->GetReadPtr(planes[i]);
		sv.stride[i]=src->GetPitch(planes[i]);
		if (edge!=NULL)
		{
			ev.data[i]=(*edge)->GetReadPtr(planes[i]);
			ev.stride[i]=(*edge)->GetPitch(planes[i]);
		}
		ov.data[i]=dst->GetWritePtr(planes[i]);
		ov.stride[i]=dst->GetPitch(planes[i]);
	}

	Public_MT_Data_Thread MT_ThreadGF[MAX_MT_THREADS];
	MT_Data_Info_WarpSharp MT_DataGF[MAX_MT_THREADS];

	memcpy(MT_ThreadGF,MT_Thread,sizeof(Public_MT_Data_Thread)*MAX_MT_THREADS);
	memcpy(MT_DataGF,MT_Data,sizeof(MT_Data_Info_WarpSharp)*MAX_MT_THREADS);

	int8_t idxPool=-1;

	for(uint8_t i=0; i<threads_number; i++)
		MT_ThreadGF[i].pData=(void *)MT_DataGF;

	if (threads_number>1)
	{
		if ((!poolInterface->RequestThreadPool(UserId,idxPool,threads_number,MT_ThreadGF)) || (idxPool==-1))
			env->ThrowError("%s: Error with the TheadPool while requesting threadpool!",name);
	}

	ExtPool pool(UserId,idxPool,threads_number,MT_ThreadGF,MT_DataGF);
	bool ok=true;
	char msg[512];

	msg[0]=0;
	try
	{
		engine->Process(sv,ev,ov,(threads_number>1) ? &pool:NULL);
	}
	catch(const std::exception &e)
	{
		ok=false;
		strncpy(msg,e.what(),sizeof(msg)-1);
		msg[sizeof(msg)-1]=0;
	}

	if (threads_number>1)
	{
		for(uint8_t i=0; i<threads_number; i++)
			MT_ThreadGF[i].f_process=0;

		poolInterface->ReleaseThreadPool(UserId,sleep,idxPool);
	}

	if (!ok) env->ThrowError("%s: %s",name,msg);

	if (isAlphaChannel && !grey)
	{
		// The engine doesn't touch the alpha plane: copy it (aWarp4: take one sample of 4x4).
		const int ps=vi.ComponentSize();
		const unsigned char *pa=src->GetReadPtr(PLANAR_A);
		unsigned char *pd=dst->GetWritePtr(PLANAR_A);
		const int sp=src->GetPitch(PLANAR_A),dp=dst->GetPitch(PLANAR_A);
		const int h=dst->GetHeight(PLANAR_A),w=dst->GetRowSize(PLANAR_A)/ps;

		if (pa!=NULL && pd!=NULL)
		{
			for(int y=0; y<h; y++)
			{
				if (srcmul==1) memcpy(pd+(size_t)y*dp,pa+(size_t)y*sp,(size_t)w*ps);
				else
				{
					for(int x=0; x<w; x++)
						memcpy(pd+(size_t)y*dp+(size_t)x*ps,pa+(size_t)(y*srcmul)*sp+(size_t)(x*srcmul)*ps,ps);
				}
			}
		}
	}

	return(dst);
}

// Builds the engine of a filter, the error message goes to the user.
static awx::Engine *Ext_CreateEngine(const char *name,const awx::Params &p,const VideoInfo &vi,bool grey,uint8_t threads,
	IScriptEnvironment *env)
{
	awx::Format f;

	f.width=vi.width;
	f.height=vi.height;
	f.bits=vi.BitsPerComponent();
	f.planes=grey ? 1:3;
	f.ssw=grey ? 0:vi.GetPlaneWidthSubsampling(PLANAR_U);
	f.ssh=grey ? 0:vi.GetPlaneHeightSubsampling(PLANAR_U);

	awx::Params q=p;

	q.sse41=aWarpSharp_Enable_SSE41;

	try
	{
		return(new awx::Engine(q,f));
	}
	catch(const std::exception &e)
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("%s: %s",name,e.what());
	}
	return(NULL);
}


static void CopyPlane(PVideoFrame &src, PVideoFrame &dst, int plane, const VideoInfo &dst_vi)
{
  const int src_pitch = src->GetPitch(plane);
  const int dst_pitch = dst->GetPitch(plane);
  const unsigned char *psrc = src->GetReadPtr(plane);
  unsigned char *pdst = dst->GetWritePtr(plane);
  const int dst_row_size = dst->GetRowSize(plane);
  int height = dst->GetHeight(plane);

  if ((dst_pitch==src_pitch) && (dst_pitch==dst_row_size))
    memcpy(pdst, psrc, dst_pitch*height);
  else
    for (; height--; psrc += src_pitch, pdst += dst_pitch)
      memcpy(pdst, psrc, dst_row_size);
}


static uint8_t CreateMTData(MT_Data_Info_WarpSharp MT_Data[],uint8_t threads_number,uint8_t max_threads,int32_t size_x,int32_t size_y,int UV_w,int UV_h)
{
	int32_t _y_min,_dh;

	if ((max_threads<=1) || (max_threads>threads_number))
	{
		MT_Data[0].top=true;
		MT_Data[0].bottom=true;
		MT_Data[0].src_Y_h_min=0;
		MT_Data[0].dst_Y_h_min=0;
		MT_Data[0].src_Y_h_max=size_y;
		MT_Data[0].dst_Y_h_max=size_y;
		MT_Data[0].src_UV_h_min=0;
		MT_Data[0].dst_UV_h_min=0;
		if (UV_h>0)
		{
			MT_Data[0].src_UV_h_max=size_y >> UV_h;
			MT_Data[0].dst_UV_h_max=size_y >> UV_h;
		}
		else
		{
			MT_Data[0].src_UV_h_max=size_y;
			MT_Data[0].dst_UV_h_max=size_y;
		}
		MT_Data[0].src_Y_w=size_x;
		MT_Data[0].dst_Y_w=size_x;
		if (UV_w>0)
		{
			MT_Data[0].src_UV_w=size_x >> UV_w;
			MT_Data[0].dst_UV_w=size_x >> UV_w;
		}
		else
		{
			MT_Data[0].src_UV_w=size_x;
			MT_Data[0].dst_UV_w=size_x;
		}
		return(1);
	}

	int32_t src_dh_Y,dst_dh_Y;
	int32_t h_y;
	uint8_t i,vmax=1;

	dst_dh_Y=(size_y+(uint32_t)max_threads-1)/(uint32_t)max_threads;
	if (dst_dh_Y<16) dst_dh_Y=16;
	if ((dst_dh_Y & 3)!=0) dst_dh_Y=((dst_dh_Y+3) >> 2) << 2;

	src_dh_Y=dst_dh_Y;

	_y_min=size_y;
	_dh=dst_dh_Y;

	h_y=_dh;
	while (h_y<(_y_min-16))
	{
		vmax++;
		h_y+=_dh;
	}

	if (vmax==1)
	{
		MT_Data[0].top=true;
		MT_Data[0].bottom=true;
		MT_Data[0].src_Y_h_min=0;
		MT_Data[0].dst_Y_h_min=0;
		MT_Data[0].src_Y_h_max=size_y;
		MT_Data[0].dst_Y_h_max=size_y;
		MT_Data[0].src_UV_h_min=0;
		MT_Data[0].dst_UV_h_min=0;
		if (UV_h>0)
		{
			MT_Data[0].src_UV_h_max=size_y >> UV_h;
			MT_Data[0].dst_UV_h_max=size_y >> UV_h;
		}
		else
		{
			MT_Data[0].src_UV_h_max=size_y;
			MT_Data[0].dst_UV_h_max=size_y;
		}
		MT_Data[0].src_Y_w=size_x;
		MT_Data[0].dst_Y_w=size_x;
		if (UV_w>0)
		{
			MT_Data[0].src_UV_w=size_x >> UV_w;
			MT_Data[0].dst_UV_w=size_x >> UV_w;
		}
		else
		{
			MT_Data[0].src_UV_w=size_x;
			MT_Data[0].dst_UV_w=size_x;
		}
		return(1);
	}

	// Rebalance thread partitions to reduce the size difference
	// between the last partition and the others.
	int32_t tab_src_dh_Y[MAX_MT_THREADS],tab_dst_dh_Y[MAX_MT_THREADS];
	int32_t tab_src_dh_UV[MAX_MT_THREADS],tab_dst_dh_UV[MAX_MT_THREADS];
	int32_t current_dh;
	uint8_t current_i;

	for (uint8_t i=0; i<(vmax-1); i++)
	{
		tab_src_dh_Y[i]=src_dh_Y;
		tab_dst_dh_Y[i]=dst_dh_Y;		
	}
	tab_src_dh_Y[vmax-1]=size_y-(vmax-1)*src_dh_Y;
	tab_dst_dh_Y[vmax-1]=size_y-(vmax-1)*dst_dh_Y;
	
	current_i=vmax-2;
	current_dh=src_dh_Y;
	while (tab_src_dh_Y[vmax-1]>(current_dh+4))
	{
		tab_src_dh_Y[vmax-1]-=4;
		tab_src_dh_Y[current_i]+=4;
		if (current_i==0)
		{
			current_i=vmax-2;
			current_dh+=4;
		}
		else current_i--;
	}
	current_i=vmax-2;
	current_dh=dst_dh_Y;
	while (tab_dst_dh_Y[vmax-1]>(current_dh+4))
	{
		tab_dst_dh_Y[vmax-1]-=4;
		tab_dst_dh_Y[current_i]+=4;
		if (current_i==0)
		{
			current_i=vmax-2;
			current_dh+=4;
		}
		else current_i--;
	}

	if (UV_h>0)
	{
		for (uint8_t i=0; i<vmax; i++)
		{
			tab_src_dh_UV[i]=tab_src_dh_Y[i]>>UV_h;
			tab_dst_dh_UV[i]=tab_dst_dh_Y[i]>>UV_h;
		}
	}
	else
	{
		for (uint8_t i=0; i<vmax; i++)
		{
			tab_src_dh_UV[i]=tab_src_dh_Y[i];
			tab_dst_dh_UV[i]=tab_dst_dh_Y[i];
		}
	}

	MT_Data[0].top=true;
	MT_Data[0].bottom=false;
	MT_Data[0].src_Y_h_min=0;
	MT_Data[0].src_Y_h_max=tab_src_dh_Y[0];
	MT_Data[0].dst_Y_h_min=0;
	MT_Data[0].dst_Y_h_max=tab_dst_dh_Y[0];
	MT_Data[0].src_UV_h_min=0;
	MT_Data[0].src_UV_h_max=tab_src_dh_UV[0];
	MT_Data[0].dst_UV_h_min=0;
	MT_Data[0].dst_UV_h_max=tab_dst_dh_UV[0];
	
	for (uint8_t i=1; i<vmax; i++)
	{
		MT_Data[i].top=false;
		MT_Data[i].bottom=false;
		MT_Data[i].src_Y_h_min=MT_Data[i-1].src_Y_h_max;
		MT_Data[i].src_Y_h_max=MT_Data[i].src_Y_h_min+tab_src_dh_Y[i];
		MT_Data[i].dst_Y_h_min=MT_Data[i-1].dst_Y_h_max;
		MT_Data[i].dst_Y_h_max=MT_Data[i].dst_Y_h_min+tab_dst_dh_Y[i];
		MT_Data[i].src_UV_h_min=MT_Data[i-1].src_UV_h_max;
		MT_Data[i].src_UV_h_max=MT_Data[i].src_UV_h_min+tab_src_dh_UV[i];
		MT_Data[i].dst_UV_h_min=MT_Data[i-1].dst_UV_h_max;
		MT_Data[i].dst_UV_h_max=MT_Data[i].dst_UV_h_min+tab_dst_dh_UV[i];	
	}
	MT_Data[vmax-1].bottom=true;

	for (i=0; i<vmax; i++)
	{
		MT_Data[i].src_Y_w=size_x;
		MT_Data[i].dst_Y_w=size_x;
		if (UV_w>0)
		{
			MT_Data[i].src_UV_w=size_x >> UV_w;
			MT_Data[i].dst_UV_w=size_x >> UV_w;
		}
		else
		{
			MT_Data[i].src_UV_w=size_x;
			MT_Data[i].dst_UV_w=size_x;
		}
	}

	return(vmax);
}


aWarpSharp::aWarpSharp(PClip _child, int _thresh, int _blur_level, int _blur_type, int _depth, int _chroma, int _depthC,
	bool _cplace_mpeg2_flag, int _blur_levelV, int _depthV, int _depthVC, int _blur_levelC, int _blur_levelVC,
	int _threshC,bool _original,int _original_depth,bool _original_show,
	int _mask,int _wmode,
	uint8_t _threads,bool _sleep, bool negativePrefetch,bool _avsp,IScriptEnvironment *env) :
    GenericVideoFilter(_child), thresh(_thresh), blur_level(_blur_level), blur_type(_blur_type), depth(_depth),
		chroma(_chroma), depthC(_depthC), cplace_mpeg2_flag(_cplace_mpeg2_flag), blur_levelV(_blur_levelV),
		depthV(_depthV),depthVC(_depthVC),blur_levelC(_blur_levelC),blur_levelVC(_blur_levelVC),threshC(_threshC),
		original(_original),original_show(_original_show),original_depth(_original_depth),
		sleep(_sleep),threads(_threads),avsp(_avsp)
{
	grey = vi.IsY();
	isRGBPfamily = vi.IsPlanarRGB() || vi.IsPlanarRGBA();
	isAlphaChannel = vi.IsYUVA() || vi.IsPlanarRGBA();

	pixelsize = (uint8_t)vi.ComponentSize(); // AVS16
	bits_per_pixel = (uint8_t)vi.BitsPerComponent();

	UserId=0;

	if (grey) chroma = 1;

	if (pixelsize>4)
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aWarpSharp: Only 8 -> 32 bits supported");
	}
	if (!(vi.IsYUV() && vi.IsPlanar()))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aWarpSharp: Planar YUV input is required");
	}
	if ((thresh<0) || (thresh>255))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aWarpSharp: 'thresh' must be 0..255");
	}
	if ((threshC<0) || (threshC>255))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aWarpSharp: 'threshC' must be 0..255");
	}
	if (blur_level<0)
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aWarpSharp: 'blur' must be >=0");
	}
	if (blur_levelV<0)
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aWarpSharp: 'blurV' must be >=0");
	}
	if (blur_levelC<0)
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aWarpSharp: 'blurC' must be >=0");
	}
	if (blur_levelVC<0)
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aWarpSharp: 'blurVC' must be >=0");
	}
	if ((blur_type<0) || (blur_type>4))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aWarpSharp: 'type' must be 0..4");
	}
	if ((depth<-128) || (depth>127))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aWarpSharp: 'depth' must be -128..127");
	}
	if ((depthC<-128) || (depthC>127))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aWarpSharp: 'depthC' must be -128..127");
	}
	if ((chroma<0) || (chroma>6))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aWarpSharp: 'chroma' must be 0..6");
	}
	if ((depthV<-128) || (depthV>127))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aWarpSharp: 'depthV' must be -128..127");
	}
	if ((depthVC<-128) || (depthVC>127))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aWarpSharp: 'depthVC' must be -128..127");
	}

	mask=_mask;
	wmode=_wmode;
	ext_engine=NULL;
	if ((mask<0) || (mask>1))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aWarpSharp: 'mask' must be 0,1");
	}
	if ((wmode<0) || (wmode>1))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aWarpSharp: 'wmode' must be 0,1");
	}
	use_ext=(pixelsize==4) || (mask!=0) || (wmode!=0) || (blur_type>=2) || original;
	if (use_ext)
	{
		awx::Params p;

		p.kind=original ? awx::KindWarpSharp : awx::KindWarpSharp2;
		p.thresh=thresh; p.threshC=threshC;
		p.blur=blur_level; p.blurV=blur_levelV; p.blurC=blur_levelC; p.blurVC=blur_levelVC;
		p.type=blur_type;
		p.depth=depth; p.depthV=depthV; p.depthC=depthC; p.depthVC=depthVC;
		p.chroma=chroma;
		p.mpeg2=cplace_mpeg2_flag;
		p.mask=mask; p.wmode=wmode;
		p.original=original; p.origDepth=original_depth; p.origShow=original_show;

		ext_engine=Ext_CreateEngine("aWarpSharp",p,vi,grey,threads,env);
	}

	StaticThreadpoolF=StaticThreadpool;

	for (uint8_t i=0; i<MAX_MT_THREADS; i++)
	{
		MT_Thread[i].pClass=this;
		MT_Thread[i].f_process=0;
		MT_Thread[i].thread_Id=(uint8_t)i;
		MT_Thread[i].pFunc=StaticThreadpoolF;
	}

	const int shift_w = (!grey && vi.IsPlanar() && !isRGBPfamily) ? vi.GetPlaneWidthSubsampling(PLANAR_U) : 0;
	const int shift_h = (!grey && vi.IsPlanar() && !isRGBPfamily) ? vi.GetPlaneHeightSubsampling(PLANAR_U) : 0;

	if (vi.height<32) threads_number = 1;
	else threads_number = threads;

	threads_number=CreateMTData(MT_Data,threads,threads_number,vi.width,vi.height,shift_w,shift_h);

	if (threads_number>1)
	{
		if (!poolInterface->GetUserId(UserId))
		{
			poolInterface->DeAllocateAllThreads(true);
			env->ThrowError("aWarpSharp: Error with the TheadPool while getting UserId!");
		}
		if (!poolInterface->EnableAllowSeveral(UserId))
		{
			poolInterface->DeAllocateAllThreads(true);
			env->ThrowError("aWarpSharp: Error with the TheadPool while allowing multiple request on UserId!");
		}
		if (negativePrefetch)
		{
			if (!poolInterface->DisableWaitonRequest(UserId))
			{
				poolInterface->DeAllocateAllThreads(true);
				env->ThrowError("aWarpSharp: Error with the TheadPool while disabling wait on request on UserId!");
			}
		}
	}

	has_at_least_v8=true;
	try { env->CheckVersion(8); } catch (const AvisynthError&) { has_at_least_v8=false; }
}



aWarpSharp::~aWarpSharp()
{
	delete ext_engine;
	if (threads_number>1) poolInterface->RemoveUserId(UserId);
	if (threads>1) poolInterface->DeAllocateAllThreads(true);
}


int __stdcall aWarpSharp::SetCacheHints(int cachehints,int frame_range)
{
  switch (cachehints)
  {
  case CACHE_GET_MTMODE :
    return MT_NICE_FILTER;
  default :
    return 0;
  }
}



void aWarpSharp::StaticThreadpool(void *ptr)
{
	Public_MT_Data_Thread *data=(Public_MT_Data_Thread *)ptr;
	aWarpSharp *ptrClass=(aWarpSharp *)data->pClass;

	MT_Data_Info_WarpSharp *mt_data_inf=((MT_Data_Info_WarpSharp *)data->pData)+data->thread_Id;
	
	switch(data->f_process)
	{
		case 1 :
			Sobel_8_MT((const unsigned char *)mt_data_inf->src_Y1,(unsigned char *)mt_data_inf->dst_Y1,
				mt_data_inf->src_pitch_Y1,mt_data_inf->src_pitch_Y2,mt_data_inf->src_Y_h,
				mt_data_inf->row_size_Y2,ptrClass->thresh,mt_data_inf->src_Y_h_min,mt_data_inf->src_Y_h_max,
				mt_data_inf->top,mt_data_inf->bottom);
			break;
		case 2 :
			BlurR2_8_MT_H((unsigned char *const)mt_data_inf->dst_Y1,(unsigned char *const)mt_data_inf->dst_Y2,
				mt_data_inf->src_pitch_Y2,mt_data_inf->dst_pitch_Y2,mt_data_inf->dst_Y_h,
				mt_data_inf->row_size_Y2,true,mt_data_inf->dst_Y_h_min,mt_data_inf->dst_Y_h_max);
			break;
		case 3 :
			BlurR2_8_MT_V((unsigned char *const)mt_data_inf->dst_Y1,(unsigned char *const)mt_data_inf->dst_Y2,
				mt_data_inf->src_pitch_Y2,mt_data_inf->dst_pitch_Y2,mt_data_inf->dst_Y_h,
				mt_data_inf->row_size_Y2,true,mt_data_inf->dst_Y_h_min,mt_data_inf->dst_Y_h_max);
			break;
		case 4 :
			BlurR6_8_MT_H((unsigned char *const)mt_data_inf->dst_Y1,(unsigned char *const)mt_data_inf->dst_Y2,
				mt_data_inf->src_pitch_Y2,mt_data_inf->dst_pitch_Y2,mt_data_inf->dst_Y_h,
				mt_data_inf->row_size_Y2,true,mt_data_inf->dst_Y_h_min,mt_data_inf->dst_Y_h_max);
			break;
		case 5 :
			BlurR6_8_MT_V((unsigned char *const)mt_data_inf->dst_Y1,(unsigned char *const)mt_data_inf->dst_Y2,
				mt_data_inf->src_pitch_Y2,mt_data_inf->dst_pitch_Y2,mt_data_inf->dst_Y_h,
				mt_data_inf->row_size_Y2,true,mt_data_inf->dst_Y_h_min,mt_data_inf->dst_Y_h_max);
			break;
		case 6 :
			BlurR2_8_MT_H((unsigned char *const)mt_data_inf->dst_Y1,(unsigned char *const)mt_data_inf->dst_Y2,
				mt_data_inf->src_pitch_Y2,mt_data_inf->dst_pitch_Y2,mt_data_inf->dst_Y_h,
				mt_data_inf->row_size_Y2,mt_data_inf->processH,mt_data_inf->dst_Y_h_min,mt_data_inf->dst_Y_h_max);
			break;
		case 7 :
			BlurR2_8_MT_V((unsigned char *const)mt_data_inf->dst_Y1,(unsigned char *const)mt_data_inf->dst_Y2,
				mt_data_inf->src_pitch_Y2,mt_data_inf->dst_pitch_Y2,mt_data_inf->dst_Y_h,
				mt_data_inf->row_size_Y2,mt_data_inf->processV,mt_data_inf->dst_Y_h_min,mt_data_inf->dst_Y_h_max);
			break;
		case 8 :
			BlurR6_8_MT_H((unsigned char *const)mt_data_inf->dst_Y1,(unsigned char *const)mt_data_inf->dst_Y2,
				mt_data_inf->src_pitch_Y2,mt_data_inf->dst_pitch_Y2,mt_data_inf->dst_Y_h,
				mt_data_inf->row_size_Y2,mt_data_inf->processH,mt_data_inf->dst_Y_h_min,mt_data_inf->dst_Y_h_max);
			break;
		case 9 :
			BlurR6_8_MT_V((unsigned char *const)mt_data_inf->dst_Y1,(unsigned char *const)mt_data_inf->dst_Y2,
				mt_data_inf->src_pitch_Y2,mt_data_inf->dst_pitch_Y2,mt_data_inf->dst_Y_h,
				mt_data_inf->row_size_Y2,mt_data_inf->processV,mt_data_inf->dst_Y_h_min,mt_data_inf->dst_Y_h_max);
			break;
		case 10 :
			Warp0_8_MT((const unsigned char *)mt_data_inf->src_Y1,(const unsigned char *)mt_data_inf->src_Y2,
				(unsigned char *)mt_data_inf->dst_Y2,
				mt_data_inf->src_pitch_Y1,mt_data_inf->src_pitch_Y2,mt_data_inf->dst_pitch_Y2,
				mt_data_inf->row_size_Y3,mt_data_inf->dst_Y_h,ptrClass->depth,ptrClass->depthV,
				mt_data_inf->dst_Y_h_min,mt_data_inf->dst_Y_h_max);
			break;
		case 11 :
			Sobel_8_MT((const unsigned char *)mt_data_inf->src_U1,(unsigned char *)mt_data_inf->dst_U1,
				mt_data_inf->src_pitch_U1,mt_data_inf->src_pitch_U2,mt_data_inf->src_U_h,
				mt_data_inf->row_size_U1,ptrClass->threshC,mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max,
				mt_data_inf->top,mt_data_inf->bottom);
			Sobel_8_MT((const unsigned char *)mt_data_inf->src_V1,(unsigned char *)mt_data_inf->dst_V1,
				mt_data_inf->src_pitch_V1,mt_data_inf->src_pitch_V2,mt_data_inf->src_V_h,
				mt_data_inf->row_size_V1,ptrClass->threshC,mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max,
				mt_data_inf->top,mt_data_inf->bottom);
			break;
		case 12 :
			BlurR2_8_MT_H((unsigned char *const)mt_data_inf->dst_U1,(unsigned char *const)mt_data_inf->dst_U2,
				mt_data_inf->src_pitch_U2,mt_data_inf->dst_pitch_U2,mt_data_inf->dst_U_h,
				mt_data_inf->row_size_U1,true,mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			BlurR2_8_MT_H((unsigned char *const)mt_data_inf->dst_V1,(unsigned char *const)mt_data_inf->dst_V2,
				mt_data_inf->src_pitch_V2,mt_data_inf->dst_pitch_V2,mt_data_inf->dst_V_h,
				mt_data_inf->row_size_V1,true,mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			break;
		case 13 :
			BlurR2_8_MT_V((unsigned char *const)mt_data_inf->dst_U1,(unsigned char *const)mt_data_inf->dst_U2,
				mt_data_inf->src_pitch_U2,mt_data_inf->dst_pitch_U2,mt_data_inf->dst_U_h,
				mt_data_inf->row_size_U1,true,mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			BlurR2_8_MT_V((unsigned char *const)mt_data_inf->dst_V1,(unsigned char *const)mt_data_inf->dst_V2,
				mt_data_inf->src_pitch_V2,mt_data_inf->dst_pitch_V2,mt_data_inf->dst_V_h,
				mt_data_inf->row_size_V1,true,mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			break;
		case 14 :
			BlurR6_8_MT_H((unsigned char *const)mt_data_inf->dst_U1,(unsigned char *const)mt_data_inf->dst_U2,
				mt_data_inf->src_pitch_U2,mt_data_inf->dst_pitch_U2,mt_data_inf->dst_U_h,
				mt_data_inf->row_size_U1,true,mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			BlurR6_8_MT_H((unsigned char *const)mt_data_inf->dst_V1,(unsigned char *const)mt_data_inf->dst_V2,
				mt_data_inf->src_pitch_V2,mt_data_inf->dst_pitch_V2,mt_data_inf->dst_V_h,
				mt_data_inf->row_size_V1,true,mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			break;
		case 15 :
			BlurR6_8_MT_V((unsigned char *const)mt_data_inf->dst_U1,(unsigned char *const)mt_data_inf->dst_U2,
				mt_data_inf->src_pitch_U2,mt_data_inf->dst_pitch_U2,mt_data_inf->dst_U_h,
				mt_data_inf->row_size_U1,true,mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			BlurR6_8_MT_V((unsigned char *const)mt_data_inf->dst_V1,(unsigned char *const)mt_data_inf->dst_V2,
				mt_data_inf->src_pitch_V2,mt_data_inf->dst_pitch_V2,mt_data_inf->dst_V_h,
				mt_data_inf->row_size_V1,true,mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			break;
		case 16 :
			BlurR2_8_MT_H((unsigned char *const)mt_data_inf->dst_U1,(unsigned char *const)mt_data_inf->dst_U2,
				mt_data_inf->src_pitch_U2,mt_data_inf->dst_pitch_U2,mt_data_inf->dst_U_h,
				mt_data_inf->row_size_U1,mt_data_inf->cprocessH,
				mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			BlurR2_8_MT_H((unsigned char *const)mt_data_inf->dst_V1,(unsigned char *const)mt_data_inf->dst_V2,
				mt_data_inf->src_pitch_V2,mt_data_inf->dst_pitch_V2,mt_data_inf->dst_V_h,
				mt_data_inf->row_size_V1,mt_data_inf->cprocessH,
				mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			break;
		case 17 :
			BlurR2_8_MT_V((unsigned char *const)mt_data_inf->dst_U1,(unsigned char *const)mt_data_inf->dst_U2,
				mt_data_inf->src_pitch_U2,mt_data_inf->dst_pitch_U2,mt_data_inf->dst_U_h,
				mt_data_inf->row_size_U1,mt_data_inf->cprocessV,
				mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			BlurR2_8_MT_V((unsigned char *const)mt_data_inf->dst_V1,(unsigned char *const)mt_data_inf->dst_V2,
				mt_data_inf->src_pitch_V2,mt_data_inf->dst_pitch_V2,mt_data_inf->dst_V_h,
				mt_data_inf->row_size_V1,mt_data_inf->cprocessV,
				mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			break;
		case 18 :
			BlurR6_8_MT_H((unsigned char *const)mt_data_inf->dst_U1,(unsigned char *const)mt_data_inf->dst_U2,
				mt_data_inf->src_pitch_U2,mt_data_inf->dst_pitch_U2,mt_data_inf->dst_U_h,
				mt_data_inf->row_size_U1,mt_data_inf->cprocessH,
				mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			BlurR6_8_MT_H((unsigned char *const)mt_data_inf->dst_V1,(unsigned char *const)mt_data_inf->dst_V2,
				mt_data_inf->src_pitch_V2,mt_data_inf->dst_pitch_V2,mt_data_inf->dst_V_h,
				mt_data_inf->row_size_V1,mt_data_inf->cprocessH,
				mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			break;
		case 19 :
			BlurR6_8_MT_V((unsigned char *const)mt_data_inf->dst_U1,(unsigned char *const)mt_data_inf->dst_U2,
				mt_data_inf->src_pitch_U2,mt_data_inf->dst_pitch_U2,mt_data_inf->dst_U_h,
				mt_data_inf->row_size_U1,mt_data_inf->cprocessV,
				mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			BlurR6_8_MT_V((unsigned char *const)mt_data_inf->dst_V1,(unsigned char *const)mt_data_inf->dst_V2,
				mt_data_inf->src_pitch_V2,mt_data_inf->dst_pitch_V2,mt_data_inf->dst_V_h,
				mt_data_inf->row_size_V1,mt_data_inf->cprocessV,
				mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			break;
		case 20 :
			Warp0_8_MT((const unsigned char *)mt_data_inf->src_U1,(const unsigned char *)mt_data_inf->src_U2,
				(unsigned char *)mt_data_inf->dst_U2,
				mt_data_inf->src_pitch_U1,mt_data_inf->src_pitch_U2,mt_data_inf->dst_pitch_U2,
				mt_data_inf->row_size_U2,mt_data_inf->dst_U_h,ptrClass->depthC,ptrClass->depthVC,
				mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			Warp0_8_MT((const unsigned char *)mt_data_inf->src_V1,(const unsigned char *)mt_data_inf->src_V2,
				(unsigned char *)mt_data_inf->dst_V2,
				mt_data_inf->src_pitch_V1,mt_data_inf->src_pitch_V2,mt_data_inf->dst_pitch_V2,
				mt_data_inf->row_size_V2,mt_data_inf->dst_V_h,ptrClass->depthC,ptrClass->depthVC,
				mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			break;
		case 31 :
			GuideChroma_8_MT((const unsigned char *)mt_data_inf->src_Y2,(unsigned char *)mt_data_inf->dst_U1,
				mt_data_inf->src_pitch_Y2,mt_data_inf->src_pitch_U2,mt_data_inf->dst_U_h,
				mt_data_inf->row_size_U1,mt_data_inf->SubW_U,mt_data_inf->SubH_U,ptrClass->cplace_mpeg2_flag,
				mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			break;
		case 32 :
			Warp0_8_MT((const unsigned char *)mt_data_inf->src_U1,(const unsigned char *)mt_data_inf->src_U2,
				(unsigned char *)mt_data_inf->dst_U2,
				mt_data_inf->src_pitch_U1,mt_data_inf->src_pitch_U2,mt_data_inf->dst_pitch_U2,
				mt_data_inf->row_size_U2,mt_data_inf->dst_U_h,ptrClass->depthC,ptrClass->depthVC,
				mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			Warp0_8_MT((const unsigned char *)mt_data_inf->src_V1,(const unsigned char *)mt_data_inf->src_U2,
				(unsigned char *)mt_data_inf->dst_V2,
				mt_data_inf->src_pitch_V1,mt_data_inf->src_pitch_U2,mt_data_inf->dst_pitch_V2,
				mt_data_inf->row_size_V2,mt_data_inf->dst_V_h,ptrClass->depthC,ptrClass->depthVC,
				mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			break;
		case 34 :
			Warp0_8_MT((const unsigned char *)mt_data_inf->src_U1,(const unsigned char *)mt_data_inf->src_Y2,
				(unsigned char *)mt_data_inf->dst_U2,
				mt_data_inf->src_pitch_U1,mt_data_inf->src_pitch_Y2,mt_data_inf->dst_pitch_U2,
				mt_data_inf->row_size_U2,mt_data_inf->dst_U_h,ptrClass->depthC,ptrClass->depthVC,
				mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			Warp0_8_MT((const unsigned char *)mt_data_inf->src_V1,(const unsigned char *)mt_data_inf->src_Y2,
				(unsigned char *)mt_data_inf->dst_V2,
				mt_data_inf->src_pitch_V1,mt_data_inf->src_pitch_Y2,mt_data_inf->dst_pitch_V2,
				mt_data_inf->row_size_V2,mt_data_inf->dst_V_h,ptrClass->depthC,ptrClass->depthVC,
				mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			break;
			// 16 bits
		case 36 :
			Sobel_16_MT((const unsigned char *)mt_data_inf->src_Y1,(unsigned char *)mt_data_inf->dst_Y1,
				mt_data_inf->src_pitch_Y1,mt_data_inf->src_pitch_Y2,mt_data_inf->src_Y_h,mt_data_inf->row_size_Y2,
				ptrClass->thresh,ptrClass->bits_per_pixel,mt_data_inf->src_Y_h_min,mt_data_inf->src_Y_h_max,
				mt_data_inf->top,mt_data_inf->bottom);
			break;
		case 37 :
			BlurR2_16_MT_H((unsigned char *const)mt_data_inf->dst_Y1,(unsigned char *const)mt_data_inf->dst_Y2,
				mt_data_inf->src_pitch_Y2,mt_data_inf->dst_pitch_Y2,mt_data_inf->dst_Y_h,
				mt_data_inf->row_size_Y2,true,mt_data_inf->dst_Y_h_min,mt_data_inf->dst_Y_h_max);
			break;
		case 38 :
			BlurR2_16_MT_V((unsigned char *const)mt_data_inf->dst_Y1,(unsigned char *const)mt_data_inf->dst_Y2,
				mt_data_inf->src_pitch_Y2,mt_data_inf->dst_pitch_Y2,mt_data_inf->dst_Y_h,
				mt_data_inf->row_size_Y2,true,mt_data_inf->dst_Y_h_min,mt_data_inf->dst_Y_h_max);
			break;
		case 39 :
			BlurR6_16_MT_H((unsigned char *const)mt_data_inf->dst_Y1,(unsigned char *const)mt_data_inf->dst_Y2,
				mt_data_inf->src_pitch_Y2,mt_data_inf->dst_pitch_Y2,mt_data_inf->dst_Y_h,
				mt_data_inf->row_size_Y2,true,mt_data_inf->dst_Y_h_min,mt_data_inf->dst_Y_h_max);
			break;
		case 40 :
			BlurR6_16_MT_V((unsigned char *const)mt_data_inf->dst_Y1,(unsigned char *const)mt_data_inf->dst_Y2,
				mt_data_inf->src_pitch_Y2,mt_data_inf->dst_pitch_Y2,mt_data_inf->dst_Y_h,
				mt_data_inf->row_size_Y2,true,mt_data_inf->dst_Y_h_min,mt_data_inf->dst_Y_h_max);
			break;
		case 41 :
			BlurR2_16_MT_H((unsigned char *const)mt_data_inf->dst_Y1,(unsigned char *const)mt_data_inf->dst_Y2,
				mt_data_inf->src_pitch_Y2,mt_data_inf->dst_pitch_Y2,mt_data_inf->dst_Y_h,
				mt_data_inf->row_size_Y2,mt_data_inf->processH,mt_data_inf->dst_Y_h_min,mt_data_inf->dst_Y_h_max);
			break;
		case 42 :
			BlurR2_16_MT_V((unsigned char *const)mt_data_inf->dst_Y1,(unsigned char *const)mt_data_inf->dst_Y2,
				mt_data_inf->src_pitch_Y2,mt_data_inf->dst_pitch_Y2,mt_data_inf->dst_Y_h,
				mt_data_inf->row_size_Y2,mt_data_inf->processV,mt_data_inf->dst_Y_h_min,mt_data_inf->dst_Y_h_max);
			break;
		case 43 :
			BlurR6_16_MT_H((unsigned char *const)mt_data_inf->dst_Y1,(unsigned char *const)mt_data_inf->dst_Y2,
				mt_data_inf->src_pitch_Y2,mt_data_inf->dst_pitch_Y2,mt_data_inf->dst_Y_h,
				mt_data_inf->row_size_Y2,mt_data_inf->processH,mt_data_inf->dst_Y_h_min,mt_data_inf->dst_Y_h_max);
			break;
		case 44 :
			BlurR6_16_MT_V((unsigned char *const)mt_data_inf->dst_Y1,(unsigned char *const)mt_data_inf->dst_Y2,
				mt_data_inf->src_pitch_Y2,mt_data_inf->dst_pitch_Y2,mt_data_inf->dst_Y_h,
				mt_data_inf->row_size_Y2,mt_data_inf->processV,mt_data_inf->dst_Y_h_min,mt_data_inf->dst_Y_h_max);
			break;
		case 45 :
			warp0_u16_MT((const unsigned char *)mt_data_inf->src_Y1,(const unsigned char *)mt_data_inf->src_Y2,
				(unsigned char *)mt_data_inf->dst_Y2,mt_data_inf->src_pitch_Y1,mt_data_inf->src_pitch_Y2,mt_data_inf->dst_pitch_Y2,
				mt_data_inf->row_size_Y3 >> 1,mt_data_inf->dst_Y_h,ptrClass->depth,ptrClass->depthV,ptrClass->bits_per_pixel,
				mt_data_inf->dst_Y_h_min,mt_data_inf->dst_Y_h_max);
			break;
		case 46 :
			Sobel_16_MT((const unsigned char *)mt_data_inf->src_U1,(unsigned char *)mt_data_inf->dst_U1,
				mt_data_inf->src_pitch_U1,mt_data_inf->src_pitch_U2,mt_data_inf->src_U_h,mt_data_inf->row_size_U1,
				ptrClass->threshC,ptrClass->bits_per_pixel,mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max,
				mt_data_inf->top,mt_data_inf->bottom);
			Sobel_16_MT((const unsigned char *)mt_data_inf->src_V1,(unsigned char *)mt_data_inf->dst_V1,
				mt_data_inf->src_pitch_V1,mt_data_inf->src_pitch_V2,mt_data_inf->src_V_h,mt_data_inf->row_size_V1,
				ptrClass->threshC,ptrClass->bits_per_pixel,mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max,
				mt_data_inf->top,mt_data_inf->bottom);
			break;
		case 47 :
			BlurR2_16_MT_H((unsigned char *const)mt_data_inf->dst_U1,(unsigned char *const)mt_data_inf->dst_U2,
				mt_data_inf->src_pitch_U2,mt_data_inf->dst_pitch_U2,mt_data_inf->dst_U_h,
				mt_data_inf->row_size_U1,true,mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			BlurR2_16_MT_H((unsigned char *const)mt_data_inf->dst_V1,(unsigned char *const)mt_data_inf->dst_V2,
				mt_data_inf->src_pitch_V2,mt_data_inf->dst_pitch_V2,mt_data_inf->dst_V_h,
				mt_data_inf->row_size_V1,true,mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			break;
		case 48 :
			BlurR2_16_MT_V((unsigned char *const)mt_data_inf->dst_U1,(unsigned char *const)mt_data_inf->dst_U2,
				mt_data_inf->src_pitch_U2,mt_data_inf->dst_pitch_U2,mt_data_inf->dst_U_h,
				mt_data_inf->row_size_U1,true,mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			BlurR2_16_MT_V((unsigned char *const)mt_data_inf->dst_V1,(unsigned char *const)mt_data_inf->dst_V2,
				mt_data_inf->src_pitch_V2,mt_data_inf->dst_pitch_V2,mt_data_inf->dst_V_h,
				mt_data_inf->row_size_V1,true,mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			break;
		case 49 :
			BlurR6_16_MT_H((unsigned char *const)mt_data_inf->dst_U1,(unsigned char *const)mt_data_inf->dst_U2,
				mt_data_inf->src_pitch_U2,mt_data_inf->dst_pitch_U2,mt_data_inf->dst_U_h,
				mt_data_inf->row_size_U1,true,mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			BlurR6_16_MT_H((unsigned char *const)mt_data_inf->dst_V1,(unsigned char *const)mt_data_inf->dst_V2,
				mt_data_inf->src_pitch_V2,mt_data_inf->dst_pitch_V2,mt_data_inf->dst_V_h,
				mt_data_inf->row_size_V1,true,mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			break;
		case 50 :
			BlurR6_16_MT_V((unsigned char *const)mt_data_inf->dst_U1,(unsigned char *const)mt_data_inf->dst_U2,
				mt_data_inf->src_pitch_U2,mt_data_inf->dst_pitch_U2,mt_data_inf->dst_U_h,
				mt_data_inf->row_size_U1,true,mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			BlurR6_16_MT_V((unsigned char *const)mt_data_inf->dst_V1,(unsigned char *const)mt_data_inf->dst_V2,
				mt_data_inf->src_pitch_V2,mt_data_inf->dst_pitch_V2,mt_data_inf->dst_V_h,
				mt_data_inf->row_size_V1,true,mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			break;
		case 51 :
			BlurR2_16_MT_H((unsigned char *const)mt_data_inf->dst_U1,(unsigned char *const)mt_data_inf->dst_U2,
				mt_data_inf->src_pitch_U2,mt_data_inf->dst_pitch_U2,mt_data_inf->dst_U_h,
				mt_data_inf->row_size_U1,mt_data_inf->cprocessH,
				mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			BlurR2_16_MT_H((unsigned char *const)mt_data_inf->dst_V1,(unsigned char *const)mt_data_inf->dst_V2,
				mt_data_inf->src_pitch_V2,mt_data_inf->dst_pitch_V2,mt_data_inf->dst_V_h,
				mt_data_inf->row_size_V1,mt_data_inf->cprocessH,
				mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			break;
		case 52 :
			BlurR2_16_MT_V((unsigned char *const)mt_data_inf->dst_U1,(unsigned char *const)mt_data_inf->dst_U2,
				mt_data_inf->src_pitch_U2,mt_data_inf->dst_pitch_U2,mt_data_inf->dst_U_h,
				mt_data_inf->row_size_U1,mt_data_inf->cprocessV,
				mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			BlurR2_16_MT_V((unsigned char *const)mt_data_inf->dst_V1,(unsigned char *const)mt_data_inf->dst_V2,
				mt_data_inf->src_pitch_V2,mt_data_inf->dst_pitch_V2,mt_data_inf->dst_V_h,
				mt_data_inf->row_size_V1,mt_data_inf->cprocessV,
				mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			break;
		case 53 :
			BlurR6_16_MT_H((unsigned char *const)mt_data_inf->dst_U1,(unsigned char *const)mt_data_inf->dst_U2,
				mt_data_inf->src_pitch_U2,mt_data_inf->dst_pitch_U2,mt_data_inf->dst_U_h,
				mt_data_inf->row_size_U1,mt_data_inf->cprocessH,
				mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			BlurR6_16_MT_H((unsigned char *const)mt_data_inf->dst_V1,(unsigned char *const)mt_data_inf->dst_V2,
				mt_data_inf->src_pitch_V2,mt_data_inf->dst_pitch_V2,mt_data_inf->dst_V_h,
				mt_data_inf->row_size_V1,mt_data_inf->cprocessH,
				mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			break;
		case 54 :
			BlurR6_16_MT_V((unsigned char *const)mt_data_inf->dst_U1,(unsigned char *const)mt_data_inf->dst_U2,
				mt_data_inf->src_pitch_U2,mt_data_inf->dst_pitch_U2,mt_data_inf->dst_U_h,
				mt_data_inf->row_size_U1,mt_data_inf->cprocessV,
				mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			BlurR6_16_MT_V((unsigned char *const)mt_data_inf->dst_V1,(unsigned char *const)mt_data_inf->dst_V2,
				mt_data_inf->src_pitch_V2,mt_data_inf->dst_pitch_V2,mt_data_inf->dst_V_h,
				mt_data_inf->row_size_V1,mt_data_inf->cprocessV,
				mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			break;
		case 55 :
			warp0_u16_MT((const unsigned char *)mt_data_inf->src_U1,(const unsigned char *)mt_data_inf->src_U2,
				(unsigned char *)mt_data_inf->dst_U2,mt_data_inf->src_pitch_U1,mt_data_inf->src_pitch_U2,mt_data_inf->dst_pitch_U2,
				mt_data_inf->row_size_U2 >> 1,mt_data_inf->dst_U_h,ptrClass->depthC,ptrClass->depthVC,ptrClass->bits_per_pixel,
				mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			warp0_u16_MT((const unsigned char *)mt_data_inf->src_V1,(const unsigned char *)mt_data_inf->src_V2,
				(unsigned char *)mt_data_inf->dst_V2,mt_data_inf->src_pitch_V1,mt_data_inf->src_pitch_V2,mt_data_inf->dst_pitch_V2,
				mt_data_inf->row_size_V2 >> 1,mt_data_inf->dst_V_h,ptrClass->depthC,ptrClass->depthVC,ptrClass->bits_per_pixel,
				mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			break;
		case 66 :
			GuideChroma_16_MT((const unsigned char *)mt_data_inf->src_Y2,(unsigned char *)mt_data_inf->dst_U1,
				mt_data_inf->src_pitch_Y2,mt_data_inf->src_pitch_U2,mt_data_inf->dst_U_h,
				mt_data_inf->row_size_U1 >> 1,mt_data_inf->SubW_U,mt_data_inf->SubH_U,ptrClass->cplace_mpeg2_flag,
				mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			break;
		case 67 :
			warp0_u16_MT((const unsigned char *)mt_data_inf->src_U1,(const unsigned char *)mt_data_inf->src_U2,
				(unsigned char *)mt_data_inf->dst_U2,mt_data_inf->src_pitch_U1,mt_data_inf->src_pitch_U2,mt_data_inf->dst_pitch_U2,
				mt_data_inf->row_size_U2 >> 1,mt_data_inf->dst_U_h,ptrClass->depthC,ptrClass->depthVC,ptrClass->bits_per_pixel,
				mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			warp0_u16_MT((const unsigned char *)mt_data_inf->src_V1,(const unsigned char *)mt_data_inf->src_U2,
				(unsigned char *)mt_data_inf->dst_V2,mt_data_inf->src_pitch_V1,mt_data_inf->src_pitch_U2,mt_data_inf->dst_pitch_V2,
				mt_data_inf->row_size_V2 >> 1,mt_data_inf->dst_V_h,ptrClass->depthC,ptrClass->depthVC,ptrClass->bits_per_pixel,
				mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			break;
		case 69 :
			warp0_u16_MT((const unsigned char *)mt_data_inf->src_U1,(const unsigned char *)mt_data_inf->src_Y2,
				(unsigned char *)mt_data_inf->dst_U2,mt_data_inf->src_pitch_U1,mt_data_inf->src_pitch_Y2,mt_data_inf->dst_pitch_U2,
				mt_data_inf->row_size_U2 >> 1,mt_data_inf->dst_U_h,ptrClass->depthC,ptrClass->depthVC,ptrClass->bits_per_pixel,
				mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			warp0_u16_MT((const unsigned char *)mt_data_inf->src_V1,(const unsigned char *)mt_data_inf->src_Y2,
				(unsigned char *)mt_data_inf->dst_V2,mt_data_inf->src_pitch_V1,mt_data_inf->src_pitch_Y2,mt_data_inf->dst_pitch_V2,
				mt_data_inf->row_size_V2 >> 1,mt_data_inf->dst_V_h,ptrClass->depthC,ptrClass->depthVC,ptrClass->bits_per_pixel,
				mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			break;
		default :
			// Stages of the new functions (aWarpSharp_ext)
			if (data->f_process>=awx::FP_BASE) awx::ExtRunStage(data->f_process,mt_data_inf->ext);
			break;
	}
}


PVideoFrame aWarpSharp::GetFrame_Ext(int n, IScriptEnvironment *env)
{
	PVideoFrame src = child->GetFrame(n, env);

	return(Ext_ProcessFrame("aWarpSharp",ext_engine,vi,1,has_at_least_v8,grey,isAlphaChannel,src,NULL,MT_Thread,MT_Data,threads_number,UserId,sleep,env));
}


PVideoFrame __stdcall aWarpSharp::GetFrame(int n, IScriptEnvironment *env)
{
	if (use_ext) return(GetFrame_Ext(n,env));

	PVideoFrame src = child->GetFrame(n, env);
	PVideoFrame dst = (has_at_least_v8)?env->NewVideoFrameP(vi,&src):env->NewVideoFrame(vi,64);
	PVideoFrame tmp = env->NewVideoFrame(vi,64);

	const int32_t src_pitch_Y = src->GetPitch(PLANAR_Y);
	const int32_t dst_pitch_Y = dst->GetPitch(PLANAR_Y);
	const int32_t src_pitch_U = src->GetPitch(PLANAR_U);
	const int32_t dst_pitch_U = dst->GetPitch(PLANAR_U);
	const int32_t src_pitch_V = src->GetPitch(PLANAR_V);
	const int32_t dst_pitch_V = dst->GetPitch(PLANAR_V);

	const unsigned char *psrc_Y = src->GetReadPtr(PLANAR_Y);
	unsigned char *const wpdst_Y = dst->GetWritePtr(PLANAR_Y);
	unsigned char *pdst_Y = dst->GetWritePtr(PLANAR_Y);

	const unsigned char *psrc_U = src->GetReadPtr(PLANAR_U);
	unsigned char *const wpdst_U = dst->GetWritePtr(PLANAR_U);
	unsigned char *pdst_U = dst->GetWritePtr(PLANAR_U);

	const unsigned char *psrc_V = src->GetReadPtr(PLANAR_V);
	unsigned char *const wpdst_V = dst->GetWritePtr(PLANAR_V);
	unsigned char *pdst_V = dst->GetWritePtr(PLANAR_V);

	const int SubH_U = vi.IsY() ? 0:vi.GetPlaneHeightSubsampling(PLANAR_U);
	const int SubW_U = vi.IsY() ? 0:vi.GetPlaneWidthSubsampling(PLANAR_U);

	const int32_t src_height_Y = src->GetHeight(PLANAR_Y);
	const int32_t dst_height_Y = dst->GetHeight(PLANAR_Y);

	const int32_t src_height_U = src->GetHeight(PLANAR_U);
	const int32_t dst_height_U = dst->GetHeight(PLANAR_U);

	const int32_t src_height_V = src->GetHeight(PLANAR_V);
	const int32_t dst_height_V = dst->GetHeight(PLANAR_V);

	const int32_t src_row_size_Y = src->GetRowSize(PLANAR_Y);
	const int32_t dst_row_size_Y = dst->GetRowSize(PLANAR_Y);

	const int32_t src_row_size_U = src->GetRowSize(PLANAR_U);
	const int32_t dst_row_size_U = dst->GetRowSize(PLANAR_U);

	const int32_t src_row_size_V = src->GetRowSize(PLANAR_V);
	const int32_t dst_row_size_V = dst->GetRowSize(PLANAR_V);

	// Mask
	const int32_t tmp_pitch_Y = tmp->GetPitch(PLANAR_Y);
	const int32_t tmp_pitch_U = tmp->GetPitch(PLANAR_U);
	const int32_t tmp_pitch_V = tmp->GetPitch(PLANAR_V);

	const unsigned char *ptmp_Y = tmp->GetReadPtr(PLANAR_Y);
	unsigned char *const wptmp_Y= tmp->GetWritePtr(PLANAR_Y);
	unsigned char *dptmp_Y = tmp->GetWritePtr(PLANAR_Y);

	const unsigned char *ptmp_U = tmp->GetReadPtr(PLANAR_U);
	unsigned char *const wptmp_U = tmp->GetWritePtr(PLANAR_U);
	unsigned char *dptmp_U = tmp->GetWritePtr(PLANAR_U);

	const unsigned char *ptmp_V = tmp->GetReadPtr(PLANAR_V);
	unsigned char *const wptmp_V = tmp->GetWritePtr(PLANAR_V);
	unsigned char *dptmp_V = tmp->GetWritePtr(PLANAR_V);

	const int32_t tmp_height_Y = tmp->GetHeight(PLANAR_Y);
	const int32_t tmp_height_U = tmp->GetHeight(PLANAR_U);
	const int32_t tmp_height_V = tmp->GetHeight(PLANAR_V);

	const int32_t tmp_row_size_Y = tmp->GetRowSize(PLANAR_Y);
	const int32_t tmp_row_size_U = tmp->GetRowSize(PLANAR_U);
	const int32_t tmp_row_size_V = tmp->GetRowSize(PLANAR_V);

	const int blurL=min(blur_level,blur_levelV);
	const int blurLr=max(blur_level,blur_levelV)-blurL;
	const bool processH=blur_level>blurL,processV=blur_levelV>blurL;

	const int cblurL=min(blur_levelC,blur_levelVC);
	const int cblurLr=max(blur_levelC,blur_levelVC)-cblurL;
	const bool cprocessH=blur_levelC>cblurL,cprocessV=blur_levelVC>cblurL;

	Public_MT_Data_Thread MT_ThreadGF[MAX_MT_THREADS];
	MT_Data_Info_WarpSharp MT_DataGF[MAX_MT_THREADS];

	memcpy(MT_ThreadGF,MT_Thread,sizeof(MT_Thread));
	memcpy(MT_DataGF,MT_Data,sizeof(MT_Data));

	int8_t idxPool=-1;

	for(uint8_t i=0; i<threads_number; i++)
		MT_ThreadGF[i].pData=(void *)MT_DataGF;

	if (threads_number>1)
	{
		if ((!poolInterface->RequestThreadPool(UserId,idxPool,threads_number,MT_ThreadGF)) || (idxPool==-1))
			env->ThrowError("aWarpSharp: Error with the TheadPool while requesting threadpool!");
	}
	
	if (threads_number>1)
	{
		for(uint8_t i=0; i<threads_number; i++)
		{
			MT_DataGF[i].src_Y1=(void *)psrc_Y;
			MT_DataGF[i].src_Y2=(void *)ptmp_Y;
			MT_DataGF[i].src_pitch_Y1=src_pitch_Y;
			MT_DataGF[i].src_pitch_Y2=tmp_pitch_Y;
			MT_DataGF[i].row_size_Y1=src_row_size_Y;
			MT_DataGF[i].row_size_Y2=tmp_row_size_Y;
			MT_DataGF[i].row_size_Y3=dst_row_size_Y;
			MT_DataGF[i].dst_Y1=(void *)dptmp_Y;
			MT_DataGF[i].dst_Y2=(void *)pdst_Y;
			MT_DataGF[i].dst_pitch_Y1=tmp_pitch_Y;
			MT_DataGF[i].dst_pitch_Y2=dst_pitch_Y;

			MT_DataGF[i].src_U1=(void *)psrc_U;
			MT_DataGF[i].src_U2=(void *)ptmp_U;
			MT_DataGF[i].src_pitch_U1=src_pitch_U;
			MT_DataGF[i].src_pitch_U2=tmp_pitch_U;
			MT_DataGF[i].row_size_U1=tmp_row_size_U;
			MT_DataGF[i].row_size_U2=dst_row_size_U;
			MT_DataGF[i].dst_U1=(void *)dptmp_U;
			MT_DataGF[i].dst_U2=(void *)pdst_U;
			MT_DataGF[i].dst_pitch_U1=tmp_pitch_U;
			MT_DataGF[i].dst_pitch_U2=dst_pitch_U;

			MT_DataGF[i].src_V1=(void *)psrc_V;
			MT_DataGF[i].src_V2=(void *)ptmp_V;
			MT_DataGF[i].src_pitch_V1=src_pitch_V;
			MT_DataGF[i].src_pitch_V2=tmp_pitch_V;
			MT_DataGF[i].row_size_V1=tmp_row_size_V;
			MT_DataGF[i].row_size_V2=dst_row_size_V;
			MT_DataGF[i].dst_V1=(void *)dptmp_V;
			MT_DataGF[i].dst_V2=(void *)pdst_V;
			MT_DataGF[i].dst_pitch_V1=tmp_pitch_V;
			MT_DataGF[i].dst_pitch_V2=dst_pitch_V;

			MT_DataGF[i].src_Y_h=src_height_Y;
			MT_DataGF[i].src_U_h=src_height_U;
			MT_DataGF[i].src_V_h=src_height_V;
			MT_DataGF[i].dst_Y_h=dst_height_Y;
			MT_DataGF[i].dst_U_h=dst_height_U;
			MT_DataGF[i].dst_V_h=dst_height_V;
			MT_DataGF[i].tmp_Y_h=tmp_height_Y;
			MT_DataGF[i].tmp_U_h=tmp_height_U;
			MT_DataGF[i].tmp_V_h=tmp_height_V;

			MT_DataGF[i].processH=processH;
			MT_DataGF[i].processV=processV;
			MT_DataGF[i].cprocessH=cprocessH;
			MT_DataGF[i].cprocessV=cprocessV;
			MT_DataGF[i].SubW_U=SubW_U;
			MT_DataGF[i].SubH_U=SubH_U;
		}

		uint8_t f_proc;

		const uint8_t offs_16b=(pixelsize==1) ? 0:35;

		if (chroma!=5)
		{
			f_proc=1+offs_16b;

			for(uint8_t i=0; i<threads_number; i++)
				MT_ThreadGF[i].f_process=f_proc;
			if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);

			f_proc=(blur_type==1) ? (2+offs_16b):(4+offs_16b);

			for (int i=0; i<blurL; i++)
			{
				for(uint8_t i=0; i<threads_number; i++)
					MT_ThreadGF[i].f_process=f_proc;
				if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);

				for(uint8_t i=0; i<threads_number; i++)
					MT_ThreadGF[i].f_process++;
				if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);
			}

			f_proc=(blur_type==1) ? (6+offs_16b):(8+offs_16b);

			for (int i=0; i<blurLr; i++)
			{
				for(uint8_t i=0; i<threads_number; i++)
					MT_ThreadGF[i].f_process=f_proc;
				if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);

				for(uint8_t i=0; i<threads_number; i++)
					MT_ThreadGF[i].f_process++;
				if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);
			}

			if ((chroma!=6) && ((depth!=0) || (depthV!=0)))
			{
				f_proc=10+offs_16b;

				for(uint8_t i=0; i<threads_number; i++)
					MT_ThreadGF[i].f_process=f_proc;
				if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);
			}
			else CopyPlane(src,dst,PLANAR_Y,vi);
		}
		else CopyPlane(src,dst,PLANAR_Y,vi);

		switch (chroma)
		{
			case 0 :
				if (pixelsize==1)
				{
					SetPlane(dst,PLANAR_U,0x80,vi);
					SetPlane(dst,PLANAR_V,0x80,vi);
				}
				else
				{
					SetPlane_16(dst,PLANAR_U,0x80 << (bits_per_pixel-8),vi);
					SetPlane_16(dst,PLANAR_V,0x80 << (bits_per_pixel-8),vi);
				}
				break;
			case 1 : break;
			case 2 :
				CopyPlane(src,dst,PLANAR_U,vi);
				CopyPlane(src,dst,PLANAR_V,vi);
				break;
			case 3 :
			case 5 :
				if ((depthC!=0) || (depthVC!=0))
				{
					f_proc=11+offs_16b;

					for(uint8_t i=0; i<threads_number; i++)
						MT_ThreadGF[i].f_process=f_proc;
					if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);

					f_proc=(blur_type==1) ? (12+offs_16b):(14+offs_16b);

					for (int i=0; i<cblurL; i++)
					{
						for(uint8_t i=0; i<threads_number; i++)
							MT_ThreadGF[i].f_process=f_proc;
						if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);

						for(uint8_t i=0; i<threads_number; i++)
							MT_ThreadGF[i].f_process++;
						if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);
					}

					f_proc=(blur_type==1) ? (16+offs_16b):(18+offs_16b);

					for (int i=0; i<cblurLr; i++)
					{
						for(uint8_t i=0; i<threads_number; i++)
							MT_ThreadGF[i].f_process=f_proc;
						if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);

						for(uint8_t i=0; i<threads_number; i++)
							MT_ThreadGF[i].f_process++;
						if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);
					}

					f_proc=20+offs_16b;

					for(uint8_t i=0; i<threads_number; i++)
						MT_ThreadGF[i].f_process=f_proc;
					if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);
				}
				else
				{
					CopyPlane(src,dst,PLANAR_U,vi);
					CopyPlane(src,dst,PLANAR_V,vi);
				}
				break;
			case 4 :
			case 6 :
				if ((depthC!=0) || (depthVC!=0))
				{
					if (!vi.Is444())
					{
						if (!GuideChroma_Test(SubW_U,SubH_U)) env->ThrowError("aWarpSharp: Unsuported colorspace");
						f_proc=31+offs_16b;

						for(uint8_t i=0; i<threads_number; i++)
							MT_ThreadGF[i].f_process=f_proc;
						if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);

						f_proc=32+offs_16b;

						for(uint8_t i=0; i<threads_number; i++)
							MT_ThreadGF[i].f_process=f_proc;
						if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);
					}
					else
					{
						f_proc=34+offs_16b;

						for(uint8_t i=0; i<threads_number; i++)
							MT_ThreadGF[i].f_process=f_proc;
						if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);
					}
				}
				else
				{
					CopyPlane(src,dst,PLANAR_U,vi);
					CopyPlane(src,dst,PLANAR_V,vi);
				}
				break;
			default : break;
		}

		for(uint8_t i=0; i<threads_number; i++)
			MT_ThreadGF[i].f_process=0;

		poolInterface->ReleaseThreadPool(UserId,sleep,idxPool);
	}
	else
	{
		if (chroma!=5)
		{
			if (pixelsize==1) Sobel_8(psrc_Y,dptmp_Y,src_pitch_Y,tmp_pitch_Y,src_height_Y,tmp_row_size_Y,thresh);
			else Sobel_16(psrc_Y,dptmp_Y,src_pitch_Y,tmp_pitch_Y,src_height_Y,tmp_row_size_Y,thresh,bits_per_pixel);
			for (int i=0; i<blurL; i++)
			{
				if (pixelsize==1)
				{
					if (blur_type==1) BlurR2_8(wptmp_Y,wpdst_Y,tmp_pitch_Y,dst_pitch_Y,tmp_height_Y,tmp_row_size_Y,true,true);
					else BlurR6_8(wptmp_Y,wpdst_Y,tmp_pitch_Y,dst_pitch_Y,tmp_height_Y,tmp_row_size_Y,true,true);
				}
				else
				{
					if (blur_type==1) BlurR2_16(wptmp_Y,wpdst_Y,tmp_pitch_Y,dst_pitch_Y,tmp_height_Y,tmp_row_size_Y,true,true);
					else BlurR6_16(wptmp_Y,wpdst_Y,tmp_pitch_Y,dst_pitch_Y,tmp_height_Y,tmp_row_size_Y,true,true);
				}
			}
			for (int i=0; i<blurLr; i++)
			{
				if (pixelsize==1)
				{
					if (blur_type==1) BlurR2_8(wptmp_Y,wpdst_Y,tmp_pitch_Y,dst_pitch_Y,tmp_height_Y,tmp_row_size_Y,processH,processV);
					else BlurR6_8(wptmp_Y,wpdst_Y,tmp_pitch_Y,dst_pitch_Y,tmp_height_Y,tmp_row_size_Y,processH,processV);
				}
				else
				{
					if (blur_type==1) BlurR2_16(wptmp_Y,wpdst_Y,tmp_pitch_Y,dst_pitch_Y,tmp_height_Y,tmp_row_size_Y,processH,processV);
					else BlurR6_16(wptmp_Y,wpdst_Y,tmp_pitch_Y,dst_pitch_Y,tmp_height_Y,tmp_row_size_Y,processH,processV);
				}
			}
			if ((chroma!=6) && ((depth!=0) || (depthV!=0)))
			{
				if (pixelsize==1) Warp0_8(psrc_Y,ptmp_Y,pdst_Y,src_pitch_Y,tmp_pitch_Y,dst_pitch_Y,dst_row_size_Y,dst_height_Y,depth,depthV);
				else warp0_u16(psrc_Y,ptmp_Y,pdst_Y,src_pitch_Y,tmp_pitch_Y,dst_pitch_Y,dst_row_size_Y >> 1,dst_height_Y,
					depth,depthV,bits_per_pixel);
			}
			else CopyPlane(src,dst,PLANAR_Y,vi);
		}
		else CopyPlane(src,dst,PLANAR_Y,vi);

		switch (chroma)
		{
			case 0 :
				if (pixelsize==1)
				{
					SetPlane(dst,PLANAR_U,0x80,vi);
					SetPlane(dst,PLANAR_V,0x80,vi);
				}
				else
				{
					SetPlane_16(dst,PLANAR_U,0x80 << (bits_per_pixel-8),vi);
					SetPlane_16(dst,PLANAR_V,0x80 << (bits_per_pixel-8),vi);
				}
				break;
			case 1 : break;
			case 2 :
				CopyPlane(src,dst,PLANAR_U,vi);
				CopyPlane(src,dst,PLANAR_V,vi);
				break;
			case 3 :
			case 5 :
				if ((depthC!=0) || (depthVC!=0))
				{
					if (pixelsize==1) Sobel_8(psrc_U,dptmp_U,src_pitch_U,tmp_pitch_U,src_height_U,tmp_row_size_U,threshC);
					else Sobel_16(psrc_U,dptmp_U,src_pitch_U,tmp_pitch_U,src_height_U,tmp_row_size_U,threshC,bits_per_pixel);
					for (int i=0; i<cblurL; i++)
					{
						if (pixelsize==1)
						{
							if (blur_type==1) BlurR2_8(wptmp_U,wpdst_U,tmp_pitch_U,dst_pitch_U,tmp_height_U,tmp_row_size_U,true,true);
							else BlurR6_8(wptmp_U,wpdst_U,tmp_pitch_U,dst_pitch_U,tmp_height_U,tmp_row_size_U,true,true);
						}
						else
						{
							if (blur_type==1) BlurR2_16(wptmp_U,wpdst_U,tmp_pitch_U,dst_pitch_U,tmp_height_U,tmp_row_size_U,true,true);
							else BlurR6_16(wptmp_U,wpdst_U,tmp_pitch_U,dst_pitch_U,tmp_height_U,tmp_row_size_U,true,true);
						}
					}
					for (int i=0; i<cblurLr; i++)
					{
						if (pixelsize==1)
						{
							if (blur_type==1) BlurR2_8(wptmp_U,wpdst_U,tmp_pitch_U,dst_pitch_U,tmp_height_U,tmp_row_size_U,cprocessH,cprocessV);
							else BlurR6_8(wptmp_U,wpdst_U,tmp_pitch_U,dst_pitch_U,tmp_height_U,tmp_row_size_U,cprocessH,cprocessV);
						}
						else
						{
							if (blur_type==1) BlurR2_16(wptmp_U,wpdst_U,tmp_pitch_U,dst_pitch_U,tmp_height_U,tmp_row_size_U,cprocessH,cprocessV);
							else BlurR6_16(wptmp_U,wpdst_U,tmp_pitch_U,dst_pitch_U,tmp_height_U,tmp_row_size_U,cprocessH,cprocessV);
						}
					}
					if (pixelsize==1) Warp0_8(psrc_U,ptmp_U,pdst_U,src_pitch_U,tmp_pitch_U,dst_pitch_U,dst_row_size_U,dst_height_U,depthC,depthVC);
					else warp0_u16(psrc_U,ptmp_U,pdst_U,src_pitch_U,tmp_pitch_U,dst_pitch_U,dst_row_size_U >> 1,dst_height_U,
						depthC,depthVC,bits_per_pixel);

					if (pixelsize==1) Sobel_8(psrc_V,dptmp_V,src_pitch_V,tmp_pitch_V,src_height_V,tmp_row_size_V,threshC);
					else Sobel_16(psrc_V,dptmp_V,src_pitch_V,tmp_pitch_V,src_height_V,tmp_row_size_V,threshC,bits_per_pixel);
					for (int i=0; i<cblurL; i++)
					{
						if (pixelsize==1)
						{
							if (blur_type==1) BlurR2_8(wptmp_V,wpdst_V,tmp_pitch_V,dst_pitch_V,tmp_height_V,tmp_row_size_V,true,true);
							else BlurR6_8(wptmp_V,wpdst_V,tmp_pitch_V,dst_pitch_V,tmp_height_V,tmp_row_size_V,true,true);
						}
						else
						{
							if (blur_type==1) BlurR2_16(wptmp_V,wpdst_V,tmp_pitch_V,dst_pitch_V,tmp_height_V,tmp_row_size_V,true,true);
							else BlurR6_16(wptmp_V,wpdst_V,tmp_pitch_V,dst_pitch_V,tmp_height_V,tmp_row_size_V,true,true);
						}
					}
					for (int i=0; i<cblurLr; i++)
					{
						if (pixelsize==1)
						{
							if (blur_type==1) BlurR2_8(wptmp_V,wpdst_V,tmp_pitch_V,dst_pitch_V,tmp_height_V,tmp_row_size_V,cprocessH,cprocessV);
							else BlurR6_8(wptmp_V,wpdst_V,tmp_pitch_V,dst_pitch_V,tmp_height_V,tmp_row_size_V,cprocessH,cprocessV);
						}
						else
						{
							if (blur_type==1) BlurR2_16(wptmp_V,wpdst_V,tmp_pitch_V,dst_pitch_V,tmp_height_V,tmp_row_size_V,cprocessH,cprocessV);
							else BlurR6_16(wptmp_V,wpdst_V,tmp_pitch_V,dst_pitch_V,tmp_height_V,tmp_row_size_V,cprocessH,cprocessV);
						}
					}
					if (pixelsize==1) Warp0_8(psrc_V,ptmp_V,pdst_V,src_pitch_V,tmp_pitch_V,dst_pitch_V,dst_row_size_V,dst_height_V,depthC,depthVC);
					else warp0_u16(psrc_V,ptmp_V,pdst_V,src_pitch_V,tmp_pitch_V,dst_pitch_V,dst_row_size_V >> 1,dst_height_V,
						depthC,depthVC,bits_per_pixel);
				}
				else
				{
					CopyPlane(src,dst,PLANAR_U,vi);
					CopyPlane(src,dst,PLANAR_V,vi);
				}
				break;
			case 4 :
			case 6 :
				if ((depthC!=0) || (depthVC!=0))
				{
					if (!vi.Is444())
					{
						const bool testC=(pixelsize==1) ? GuideChroma_8(ptmp_Y,dptmp_U,tmp_pitch_Y,tmp_pitch_U,tmp_height_U,tmp_row_size_U,SubW_U,
							SubH_U,cplace_mpeg2_flag):GuideChroma_16(ptmp_Y,dptmp_U,tmp_pitch_Y,tmp_pitch_U,tmp_height_U,tmp_row_size_U >> 1,SubW_U,
							SubH_U,cplace_mpeg2_flag);

						if (!testC) env->ThrowError("aWarpSharp: Unsuported colorspace");
						if (pixelsize==1)
						{
							Warp0_8(psrc_U,ptmp_U,pdst_U,src_pitch_U,tmp_pitch_U,dst_pitch_U,dst_row_size_U,dst_height_U,depthC,depthVC);
							Warp0_8(psrc_V,ptmp_U,pdst_V,src_pitch_V,tmp_pitch_U,dst_pitch_V,dst_row_size_V,dst_height_V,depthC,depthVC);
						}
						else
						{
							warp0_u16(psrc_U,ptmp_U,pdst_U,src_pitch_U,tmp_pitch_U,dst_pitch_U,dst_row_size_U >> 1,dst_height_U,
								depthC,depthVC,bits_per_pixel);
							warp0_u16(psrc_V,ptmp_U,pdst_V,src_pitch_V,tmp_pitch_U,dst_pitch_V,dst_row_size_V >> 1,dst_height_V,
								depthC,depthVC,bits_per_pixel);
						}
					}
					else
					{
						if (pixelsize==1)
						{
							Warp0_8(psrc_U,ptmp_Y,pdst_U,src_pitch_U,tmp_pitch_Y,dst_pitch_U,dst_row_size_U,dst_height_U,depthC,depthVC);
							Warp0_8(psrc_V,ptmp_Y,pdst_V,src_pitch_V,tmp_pitch_Y,dst_pitch_V,dst_row_size_V,dst_height_V,depthC,depthVC);
						}
						else
						{
							warp0_u16(psrc_U,ptmp_Y,pdst_U,src_pitch_U,tmp_pitch_Y,dst_pitch_U,dst_row_size_U >> 1,dst_height_U,
								depthC,depthVC,bits_per_pixel);
							warp0_u16(psrc_V,ptmp_Y,pdst_V,src_pitch_V,tmp_pitch_Y,dst_pitch_V,dst_row_size_V >> 1,dst_height_V,
								depthC,depthVC,bits_per_pixel);
						}
					}
				}
				else
				{
					CopyPlane(src,dst,PLANAR_U,vi);
					CopyPlane(src,dst,PLANAR_V,vi);
				}
				break;
			default : break;
		}
	}

	return(dst);
}


aSobel::aSobel(PClip _child, int _thresh, int _chroma, int _threshC,int _mask,uint8_t _threads,bool _sleep, bool negativePrefetch,
	bool _avsp, IScriptEnvironment *env) :
    GenericVideoFilter(_child), thresh(_thresh), chroma(_chroma),threshC(_threshC),sleep(_sleep),threads(_threads),avsp(_avsp)
{
	grey = vi.IsY();
	isRGBPfamily = vi.IsPlanarRGB() || vi.IsPlanarRGBA();
	isAlphaChannel = vi.IsYUVA() || vi.IsPlanarRGBA();

	pixelsize = (uint8_t)vi.ComponentSize(); // AVS16
	bits_per_pixel = (uint8_t)vi.BitsPerComponent();

	UserId=0;

    if (grey) chroma = 1;

	if (pixelsize>4)
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aSobel: Only 8 -> 32 bits supported");
	}
	if (!(vi.IsYUV() && vi.IsPlanar()))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aSobel: Planar YUV input is required");
	}
	if ((thresh<0) || (thresh>255))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aSobel: 'thresh' must be 0..255");
	}
	if ((threshC<0) || (threshC>255))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aSobel: 'threshC' must be 0..255");
	}
	if ((chroma<0) || (chroma>6))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aSobel: 'chroma' must be 0..6");
	}

	mask=_mask;
	wmode=0;
	ext_engine=NULL;
	if ((mask<0) || (mask>1))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aSobel: 'mask' must be 0,1");
	}
	use_ext=(pixelsize==4) || (mask!=0);
	if (use_ext)
	{
		awx::Params p;

		p.kind=awx::KindSobel;
		p.thresh=thresh; p.threshC=threshC;
		p.chroma=chroma;
		p.mask=mask;

		ext_engine=Ext_CreateEngine("aSobel",p,vi,grey,threads,env);
	}

	StaticThreadpoolF=StaticThreadpool;

	for (uint8_t i=0; i<MAX_MT_THREADS; i++)
	{
		MT_Thread[i].pClass=this;
		MT_Thread[i].f_process=0;
		MT_Thread[i].thread_Id=(uint8_t)i;
		MT_Thread[i].pFunc=StaticThreadpoolF;
	}

	const int shift_w = (!grey && vi.IsPlanar() && !isRGBPfamily) ? vi.GetPlaneWidthSubsampling(PLANAR_U) : 0;
	const int shift_h = (!grey && vi.IsPlanar() && !isRGBPfamily) ? vi.GetPlaneHeightSubsampling(PLANAR_U) : 0;

	if (vi.height<32) threads_number=1;
	else threads_number=threads;
	
	threads_number=CreateMTData(MT_Data,threads,threads_number,vi.width,vi.height,shift_w,shift_h);

	if (threads_number>1)
	{
		if (!poolInterface->GetUserId(UserId))
		{
			poolInterface->DeAllocateAllThreads(true);
			env->ThrowError("aSobel: Error with the TheadPool while getting UserId!");
		}
		if (!poolInterface->EnableAllowSeveral(UserId))
		{
			poolInterface->DeAllocateAllThreads(true);
			env->ThrowError("aSobel: Error with the TheadPool while allowing multiple request on UserId!");
		}
		if (negativePrefetch)
		{
			if (!poolInterface->DisableWaitonRequest(UserId))
			{
				poolInterface->DeAllocateAllThreads(true);
				env->ThrowError("aSobel: Error with the TheadPool while disabling wait on request on UserId!");
			}
		}
	}

	has_at_least_v8=true;
	try { env->CheckVersion(8); } catch (const AvisynthError&) { has_at_least_v8=false; }
}



aSobel::~aSobel()
{
	delete ext_engine;
	if (threads_number>1) poolInterface->RemoveUserId(UserId);
	if (threads>1) poolInterface->DeAllocateAllThreads(true);
}


int __stdcall aSobel::SetCacheHints(int cachehints,int frame_range)
{
  switch (cachehints)
  {
  case CACHE_GET_MTMODE :
    return MT_NICE_FILTER;
  default :
    return 0;
  }
}


void aSobel::StaticThreadpool(void *ptr)
{
	Public_MT_Data_Thread *data=(Public_MT_Data_Thread *)ptr;
	aSobel *ptrClass=(aSobel *)data->pClass;

	MT_Data_Info_WarpSharp *mt_data_inf=((MT_Data_Info_WarpSharp *)data->pData)+data->thread_Id;
	
	switch(data->f_process)
	{
		case 1 :
			Sobel_8_MT((const unsigned char *)mt_data_inf->src_Y1,(unsigned char *)mt_data_inf->dst_Y1,
				mt_data_inf->src_pitch_Y1,mt_data_inf->dst_pitch_Y1,mt_data_inf->src_Y_h,
				mt_data_inf->row_size_Y1,ptrClass->thresh,mt_data_inf->src_Y_h_min,mt_data_inf->src_Y_h_max,
				mt_data_inf->top,mt_data_inf->bottom);
			break;
		case 2 :
			Sobel_8_MT((const unsigned char *)mt_data_inf->src_U1,(unsigned char *)mt_data_inf->dst_U1,
				mt_data_inf->src_pitch_U1,mt_data_inf->dst_pitch_U1,mt_data_inf->src_U_h,
				mt_data_inf->row_size_U1,ptrClass->threshC,mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max,
				mt_data_inf->top,mt_data_inf->bottom);
			Sobel_8_MT((const unsigned char *)mt_data_inf->src_V1,(unsigned char *)mt_data_inf->dst_V1,
				mt_data_inf->src_pitch_V1,mt_data_inf->dst_pitch_V1,mt_data_inf->src_V_h,
				mt_data_inf->row_size_V1,ptrClass->threshC,mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max,
				mt_data_inf->top,mt_data_inf->bottom);
			break;
			// 16 bits
		case 4 :
			Sobel_16_MT((const unsigned char *)mt_data_inf->src_Y1,(unsigned char *)mt_data_inf->dst_Y1,
				mt_data_inf->src_pitch_Y1,mt_data_inf->dst_pitch_Y1,mt_data_inf->src_Y_h,mt_data_inf->row_size_Y1,
				ptrClass->thresh,ptrClass->bits_per_pixel,mt_data_inf->src_Y_h_min,mt_data_inf->src_Y_h_max,
				mt_data_inf->top,mt_data_inf->bottom);
			break;
		case 5 :
			Sobel_16_MT((const unsigned char *)mt_data_inf->src_U1,(unsigned char *)mt_data_inf->dst_U1,
				mt_data_inf->src_pitch_U1,mt_data_inf->dst_pitch_U1,mt_data_inf->src_U_h,mt_data_inf->row_size_U1,
				ptrClass->threshC,ptrClass->bits_per_pixel,mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max,
				mt_data_inf->top,mt_data_inf->bottom);
			Sobel_16_MT((const unsigned char *)mt_data_inf->src_V1,(unsigned char *)mt_data_inf->dst_V1,
				mt_data_inf->src_pitch_V1,mt_data_inf->dst_pitch_V1,mt_data_inf->src_V_h,mt_data_inf->row_size_V1,
				ptrClass->threshC,ptrClass->bits_per_pixel,mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max,
				mt_data_inf->top,mt_data_inf->bottom);
			break;
		default :
			// Stages of the new functions (aWarpSharp_ext)
			if (data->f_process>=awx::FP_BASE) awx::ExtRunStage(data->f_process,mt_data_inf->ext);
			break;
	}
}


PVideoFrame aSobel::GetFrame_Ext(int n, IScriptEnvironment *env)
{
	PVideoFrame src = child->GetFrame(n, env);

	return(Ext_ProcessFrame("aSobel",ext_engine,vi,1,has_at_least_v8,grey,isAlphaChannel,src,NULL,MT_Thread,MT_Data,threads_number,UserId,sleep,env));
}


PVideoFrame __stdcall aSobel::GetFrame(int n, IScriptEnvironment *env)
{
	if (use_ext) return(GetFrame_Ext(n,env));

  PVideoFrame src = child->GetFrame(n, env);
  PVideoFrame dst = (has_at_least_v8)?env->NewVideoFrameP(vi,&src):env->NewVideoFrame(vi,64);

  const int32_t src_pitch_Y = src->GetPitch(PLANAR_Y);
  const int32_t dst_pitch_Y = dst->GetPitch(PLANAR_Y);
  const int32_t src_pitch_U = src->GetPitch(PLANAR_U);
  const int32_t dst_pitch_U = dst->GetPitch(PLANAR_U);
  const int32_t src_pitch_V = src->GetPitch(PLANAR_V);
  const int32_t dst_pitch_V = dst->GetPitch(PLANAR_V);

  const unsigned char *psrc_Y = src->GetReadPtr(PLANAR_Y);
  unsigned char *pdst_Y = dst->GetWritePtr(PLANAR_Y);
  const unsigned char *psrc_U = src->GetReadPtr(PLANAR_U);
  unsigned char *pdst_U = dst->GetWritePtr(PLANAR_U);
  const unsigned char *psrc_V = src->GetReadPtr(PLANAR_V);
  unsigned char *pdst_V = dst->GetWritePtr(PLANAR_V);

  const int32_t src_height_Y = src->GetHeight(PLANAR_Y);
  const int32_t src_height_U = src->GetHeight(PLANAR_U);
  const int32_t src_height_V = src->GetHeight(PLANAR_V);

  const int32_t dst_row_size_Y = dst->GetRowSize(PLANAR_Y);
  const int32_t dst_row_size_U = dst->GetRowSize(PLANAR_U);
  const int32_t dst_row_size_V = dst->GetRowSize(PLANAR_V);

  Public_MT_Data_Thread MT_ThreadGF[MAX_MT_THREADS];
  MT_Data_Info_WarpSharp MT_DataGF[MAX_MT_THREADS];

  memcpy(MT_ThreadGF,MT_Thread,sizeof(MT_Thread));
  memcpy(MT_DataGF,MT_Data,sizeof(MT_Data));

  for(uint8_t i=0; i<threads_number; i++)
	MT_ThreadGF[i].pData=(void *)MT_DataGF;

  int8_t idxPool=-1;

  if (threads_number>1)
  {
	  if ((!poolInterface->RequestThreadPool(UserId,idxPool,threads_number,MT_ThreadGF)) || (idxPool==-1))
		  env->ThrowError("aSobel: Error with the TheadPool while requesting threadpool!");
  }

  if (threads_number>1)
  {

	for(uint8_t i=0; i<threads_number; i++)
	{
		MT_DataGF[i].src_Y1=(void *)psrc_Y;
		MT_DataGF[i].src_pitch_Y1=src_pitch_Y;
		MT_DataGF[i].row_size_Y1=dst_row_size_Y;
		MT_DataGF[i].dst_Y1=(void *)pdst_Y;
		MT_DataGF[i].dst_pitch_Y1=dst_pitch_Y;

		MT_DataGF[i].src_U1=(void *)psrc_U;
		MT_DataGF[i].src_pitch_U1=src_pitch_U;
		MT_DataGF[i].row_size_U1=dst_row_size_U;
		MT_DataGF[i].dst_U1=(void *)pdst_U;
		MT_DataGF[i].dst_pitch_U1=dst_pitch_U;

		MT_DataGF[i].src_V1=(void *)psrc_V;
		MT_DataGF[i].src_pitch_V1=src_pitch_V;
		MT_DataGF[i].row_size_V1=dst_row_size_V;
		MT_DataGF[i].dst_V1=(void *)pdst_V;
		MT_DataGF[i].dst_pitch_V1=dst_pitch_V;

		MT_DataGF[i].src_Y_h=src_height_Y;
		MT_DataGF[i].src_U_h=src_height_U;
		MT_DataGF[i].src_V_h=src_height_V;
	}

	uint8_t f_proc;
	const uint8_t offs_16b=(pixelsize==1) ? 0:3;

  if (chroma<5)
  {
	  f_proc=1+offs_16b;

	  for(uint8_t i=0; i<threads_number; i++)
		  MT_ThreadGF[i].f_process=f_proc;
	  if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);
  }
  else CopyPlane(src,dst,PLANAR_Y,vi);

  switch (chroma)
  {
  case 0 :
	  if (pixelsize==1)
	  {
		  SetPlane(dst,PLANAR_U,0x80,vi);
		  SetPlane(dst,PLANAR_V,0x80,vi);
	  }
	  else
	  {
		  SetPlane_16(dst,PLANAR_U,0x80 << (bits_per_pixel-8),vi);
		  SetPlane_16(dst,PLANAR_V,0x80 << (bits_per_pixel-8),vi);
	  }
    break;
  case 1 : break;
  case 2 :
    CopyPlane(src,dst,PLANAR_U,vi);
    CopyPlane(src,dst,PLANAR_V,vi);
    break;
  default :
	  f_proc=2+offs_16b;

	  for(uint8_t i=0; i<threads_number; i++)
		  MT_ThreadGF[i].f_process=f_proc;
	  if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);
    break;
  }

	for(uint8_t i=0; i<threads_number; i++)
		MT_ThreadGF[i].f_process=0;

    poolInterface->ReleaseThreadPool(UserId,sleep,idxPool);
  }
  else
  {

  if (chroma<5)
  {
	if (pixelsize==1) Sobel_8(psrc_Y,pdst_Y,src_pitch_Y,dst_pitch_Y,src_height_Y,dst_row_size_Y,thresh);
	else Sobel_16(psrc_Y,pdst_Y,src_pitch_Y,dst_pitch_Y,src_height_Y,dst_row_size_Y,thresh,bits_per_pixel);
  }
  else
    CopyPlane(src,dst,PLANAR_Y,vi);

  switch (chroma)
  {
  case 0 :
	  if (pixelsize==1)
	  {
		  SetPlane(dst,PLANAR_U,0x80,vi);
		  SetPlane(dst,PLANAR_V,0x80,vi);
	  }
	  else
	  {
		  SetPlane_16(dst,PLANAR_U,0x80 << (bits_per_pixel-8),vi);
		  SetPlane_16(dst,PLANAR_V,0x80 << (bits_per_pixel-8),vi);
	  }
    break;
  case 1 : break;
  case 2 :
    CopyPlane(src,dst,PLANAR_U,vi);
    CopyPlane(src,dst,PLANAR_V,vi);
    break;
  default :
	  if (pixelsize==1)
	  {
		  Sobel_8(psrc_U,pdst_U,src_pitch_U,dst_pitch_U,src_height_U,dst_row_size_U,threshC);
		  Sobel_8(psrc_V,pdst_V,src_pitch_V,dst_pitch_V,src_height_V,dst_row_size_V,threshC);
	  }
	  else
	  {
		  Sobel_16(psrc_U,pdst_U,src_pitch_U,dst_pitch_U,src_height_U,dst_row_size_U,threshC,bits_per_pixel);
		  Sobel_16(psrc_V,pdst_V,src_pitch_V,dst_pitch_V,src_height_V,dst_row_size_V,threshC,bits_per_pixel);
	  }
    break;
  }

  }

  return dst;
}


aBlur::aBlur(PClip _child, int _blur_level, int _blur_type, int _chroma, int _blur_levelV,
	int _blur_levelC, int _blur_levelVC,uint8_t _threads,bool _sleep, bool negativePrefetch,
	bool _avsp, IScriptEnvironment *env) :
    GenericVideoFilter(_child), blur_level(_blur_level), blur_type(_blur_type), chroma(_chroma),blur_levelV(_blur_levelV),
		blur_levelC(_blur_levelC),blur_levelVC(_blur_levelVC),sleep(_sleep),threads(_threads),avsp(_avsp)
{
	grey = vi.IsY();
	isRGBPfamily = vi.IsPlanarRGB() || vi.IsPlanarRGBA();
	isAlphaChannel = vi.IsYUVA() || vi.IsPlanarRGBA();

	pixelsize = (uint8_t)vi.ComponentSize(); // AVS16
	bits_per_pixel = (uint8_t)vi.BitsPerComponent();

	UserId=0;

	if (grey) chroma = 1;

	if (pixelsize>4)
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aBlur: Only 8 -> 32 bits supported");
	}
	if (!(vi.IsYUV() && vi.IsPlanar()))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aBlur: Planar YUV input is required");
	}
	if (blur_level<0)
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aBlur: 'blur' must be >=0");
	}
	if (blur_levelV<0)
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aBlur: 'blurV' must be >=0");
	}
	if (blur_levelC<0)
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aBlur: 'blurC' must be >=0");
	}
	if (blur_levelVC<0)
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aBlur: 'blurVC' must be >=0");
	}
	if ((blur_type<0) || (blur_type>4))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aBlur: 'type' must be 0..4");
	}
	if ((chroma<0) || (chroma>6))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aBlur: 'chroma' must be 0..6");
	}

	mask=0;
	wmode=0;
	ext_engine=NULL;
	use_ext=(pixelsize==4) || (blur_type>=2);
	if (use_ext)
	{
		awx::Params p;

		p.kind=awx::KindBlur;
		p.blur=blur_level; p.blurV=blur_levelV; p.blurC=blur_levelC; p.blurVC=blur_levelVC;
		p.type=blur_type;
		p.chroma=chroma;

		ext_engine=Ext_CreateEngine("aBlur",p,vi,grey,threads,env);
	}

	StaticThreadpoolF=StaticThreadpool;

	for (uint8_t i=0; i<MAX_MT_THREADS; i++)
	{
		MT_Thread[i].pClass=this;
		MT_Thread[i].f_process=0;
		MT_Thread[i].thread_Id=(uint8_t)i;
		MT_Thread[i].pFunc=StaticThreadpoolF;
	}

	const int shift_w = (!grey && vi.IsPlanar() && !isRGBPfamily) ? vi.GetPlaneWidthSubsampling(PLANAR_U) : 0;
	const int shift_h = (!grey && vi.IsPlanar() && !isRGBPfamily) ? vi.GetPlaneHeightSubsampling(PLANAR_U) : 0;

	if (vi.height<32) threads_number=1;
	else threads_number=threads;

	threads_number=CreateMTData(MT_Data,threads,threads_number,vi.width,vi.height,shift_w,shift_h);

	if (threads_number>1)
	{
		if (!poolInterface->GetUserId(UserId))
		{
			poolInterface->DeAllocateAllThreads(true);
			env->ThrowError("aBlur: Error with the TheadPool while getting UserId!");
		}
		if (!poolInterface->EnableAllowSeveral(UserId))
		{
			poolInterface->DeAllocateAllThreads(true);
			env->ThrowError("aBlur: Error with the TheadPool while allowing multiple request on UserId!");
		}
		if (negativePrefetch)
		{
			if (!poolInterface->DisableWaitonRequest(UserId))
			{
				poolInterface->DeAllocateAllThreads(true);
				env->ThrowError("aBlur: Error with the TheadPool while disabling wait on request on UserId!");
			}
		}
	}

	has_at_least_v8=true;
	try { env->CheckVersion(8); } catch (const AvisynthError&) { has_at_least_v8=false; }
}



aBlur::~aBlur()
{
	delete ext_engine;
	if (threads_number>1) poolInterface->RemoveUserId(UserId);
	if (threads>1) poolInterface->DeAllocateAllThreads(true);
}


int __stdcall aBlur::SetCacheHints(int cachehints,int frame_range)
{
  switch (cachehints)
  {
  case CACHE_GET_MTMODE :
    return MT_NICE_FILTER;
  default :
    return 0;
  }
}


void aBlur::StaticThreadpool(void *ptr)
{
	Public_MT_Data_Thread *data=(Public_MT_Data_Thread *)ptr;

	MT_Data_Info_WarpSharp *mt_data_inf=((MT_Data_Info_WarpSharp *)data->pData)+data->thread_Id;
	
	switch(data->f_process)
	{
		case 1 :
			BlurR2_8_MT_H((unsigned char *const)mt_data_inf->src_Y1,(unsigned char *const)mt_data_inf->dst_Y1,
				mt_data_inf->src_pitch_Y1,mt_data_inf->dst_pitch_Y1,mt_data_inf->src_Y_h,mt_data_inf->row_size_Y1,true,
				mt_data_inf->src_Y_h_min,mt_data_inf->src_Y_h_max);
			break;
		case 2 :
			BlurR2_8_MT_V((unsigned char *const)mt_data_inf->src_Y1,(unsigned char *const)mt_data_inf->dst_Y1,
				mt_data_inf->src_pitch_Y1,mt_data_inf->dst_pitch_Y1,mt_data_inf->src_Y_h,mt_data_inf->row_size_Y1,true,
				mt_data_inf->src_Y_h_min,mt_data_inf->src_Y_h_max);
			break;
		case 3 :
			BlurR6_8_MT_H((unsigned char *const)mt_data_inf->src_Y1,(unsigned char *const)mt_data_inf->dst_Y1,
				mt_data_inf->src_pitch_Y1,mt_data_inf->dst_pitch_Y1,mt_data_inf->src_Y_h,mt_data_inf->row_size_Y1,true,
				mt_data_inf->src_Y_h_min,mt_data_inf->src_Y_h_max);
			break;
		case 4 :
			BlurR6_8_MT_V((unsigned char *const)mt_data_inf->src_Y1,(unsigned char *const)mt_data_inf->dst_Y1,
				mt_data_inf->src_pitch_Y1,mt_data_inf->dst_pitch_Y1,mt_data_inf->src_Y_h,mt_data_inf->row_size_Y1,true,
				mt_data_inf->src_Y_h_min,mt_data_inf->src_Y_h_max);
			break;
		case 5 :
			BlurR2_8_MT_H((unsigned char *const)mt_data_inf->src_Y1,(unsigned char *const)mt_data_inf->dst_Y1,
				mt_data_inf->src_pitch_Y1,mt_data_inf->dst_pitch_Y1,mt_data_inf->src_Y_h,mt_data_inf->row_size_Y1,
				mt_data_inf->processH,mt_data_inf->src_Y_h_min,mt_data_inf->src_Y_h_max);
			break;
		case 6 :
			BlurR2_8_MT_V((unsigned char *const)mt_data_inf->src_Y1,(unsigned char *const)mt_data_inf->dst_Y1,
				mt_data_inf->src_pitch_Y1,mt_data_inf->dst_pitch_Y1,mt_data_inf->src_Y_h,mt_data_inf->row_size_Y1,
				mt_data_inf->processV,mt_data_inf->src_Y_h_min,mt_data_inf->src_Y_h_max);
			break;
		case 7 :
			BlurR6_8_MT_H((unsigned char *const)mt_data_inf->src_Y1,(unsigned char *const)mt_data_inf->dst_Y1,
				mt_data_inf->src_pitch_Y1,mt_data_inf->dst_pitch_Y1,mt_data_inf->src_Y_h,mt_data_inf->row_size_Y1,
				mt_data_inf->processH,mt_data_inf->src_Y_h_min,mt_data_inf->src_Y_h_max);
			break;
		case 8 :
			BlurR6_8_MT_V((unsigned char *const)mt_data_inf->src_Y1,(unsigned char *const)mt_data_inf->dst_Y1,
				mt_data_inf->src_pitch_Y1,mt_data_inf->dst_pitch_Y1,mt_data_inf->src_Y_h,mt_data_inf->row_size_Y1,
				mt_data_inf->processV,mt_data_inf->src_Y_h_min,mt_data_inf->src_Y_h_max);
			break;
		case 9 :
			BlurR2_8_MT_H((unsigned char *const)mt_data_inf->src_U1,(unsigned char *const)mt_data_inf->dst_U1,
				mt_data_inf->src_pitch_U1,mt_data_inf->dst_pitch_U1,mt_data_inf->src_U_h,mt_data_inf->row_size_U1,true,
				mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			BlurR2_8_MT_H((unsigned char *const)mt_data_inf->src_V1,(unsigned char *const)mt_data_inf->dst_V1,
				mt_data_inf->src_pitch_V1,mt_data_inf->dst_pitch_V1,mt_data_inf->src_V_h,mt_data_inf->row_size_V1,true,
				mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			break;
		case 10 :
			BlurR2_8_MT_V((unsigned char *const)mt_data_inf->src_U1,(unsigned char *const)mt_data_inf->dst_U1,
				mt_data_inf->src_pitch_U1,mt_data_inf->dst_pitch_U1,mt_data_inf->src_U_h,mt_data_inf->row_size_U1,true,
				mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			BlurR2_8_MT_V((unsigned char *const)mt_data_inf->src_V1,(unsigned char *const)mt_data_inf->dst_V1,
				mt_data_inf->src_pitch_V1,mt_data_inf->dst_pitch_V1,mt_data_inf->src_V_h,mt_data_inf->row_size_V1,true,
				mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			break;
		case 11 :
			BlurR6_8_MT_H((unsigned char *const)mt_data_inf->src_U1,(unsigned char *const)mt_data_inf->dst_U1,
				mt_data_inf->src_pitch_U1,mt_data_inf->dst_pitch_U1,mt_data_inf->src_U_h,mt_data_inf->row_size_U1,true,
				mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			BlurR6_8_MT_H((unsigned char *const)mt_data_inf->src_V1,(unsigned char *const)mt_data_inf->dst_V1,
				mt_data_inf->src_pitch_V1,mt_data_inf->dst_pitch_V1,mt_data_inf->src_V_h,mt_data_inf->row_size_V1,true,
				mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			break;
		case 12 :
			BlurR6_8_MT_V((unsigned char *const)mt_data_inf->src_U1,(unsigned char *const)mt_data_inf->dst_U1,
				mt_data_inf->src_pitch_U1,mt_data_inf->dst_pitch_U1,mt_data_inf->src_U_h,mt_data_inf->row_size_U1,true,
				mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			BlurR6_8_MT_V((unsigned char *const)mt_data_inf->src_V1,(unsigned char *const)mt_data_inf->dst_V1,
				mt_data_inf->src_pitch_V1,mt_data_inf->dst_pitch_V1,mt_data_inf->src_V_h,mt_data_inf->row_size_V1,true,
				mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			break;
		case 13 :
			BlurR2_8_MT_H((unsigned char *const)mt_data_inf->src_U1,(unsigned char *const)mt_data_inf->dst_U1,
				mt_data_inf->src_pitch_U1,mt_data_inf->dst_pitch_U1,mt_data_inf->src_U_h,mt_data_inf->row_size_U1,
				mt_data_inf->cprocessH,mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			BlurR2_8_MT_H((unsigned char *const)mt_data_inf->src_V1,(unsigned char *const)mt_data_inf->dst_V1,
				mt_data_inf->src_pitch_V1,mt_data_inf->dst_pitch_V1,mt_data_inf->src_V_h,mt_data_inf->row_size_V1,
				mt_data_inf->cprocessH,mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			break;
		case 14 :
			BlurR2_8_MT_V((unsigned char *const)mt_data_inf->src_U1,(unsigned char *const)mt_data_inf->dst_U1,
				mt_data_inf->src_pitch_U1,mt_data_inf->dst_pitch_U1,mt_data_inf->src_U_h,mt_data_inf->row_size_U1,
				mt_data_inf->cprocessV,mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			BlurR2_8_MT_V((unsigned char *const)mt_data_inf->src_V1,(unsigned char *const)mt_data_inf->dst_V1,
				mt_data_inf->src_pitch_V1,mt_data_inf->dst_pitch_V1,mt_data_inf->src_V_h,mt_data_inf->row_size_V1,
				mt_data_inf->cprocessV,mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			break;
		case 15 :
			BlurR6_8_MT_H((unsigned char *const)mt_data_inf->src_U1,(unsigned char *const)mt_data_inf->dst_U1,
				mt_data_inf->src_pitch_U1,mt_data_inf->dst_pitch_U1,mt_data_inf->src_U_h,mt_data_inf->row_size_U1,
				mt_data_inf->cprocessH,mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			BlurR6_8_MT_H((unsigned char *const)mt_data_inf->src_V1,(unsigned char *const)mt_data_inf->dst_V1,
				mt_data_inf->src_pitch_V1,mt_data_inf->dst_pitch_V1,mt_data_inf->src_V_h,mt_data_inf->row_size_V1,
				mt_data_inf->cprocessH,mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			break;
		case 16 :
			BlurR6_8_MT_V((unsigned char *const)mt_data_inf->src_U1,(unsigned char *const)mt_data_inf->dst_U1,
				mt_data_inf->src_pitch_U1,mt_data_inf->dst_pitch_U1,mt_data_inf->src_U_h,mt_data_inf->row_size_U1,
				mt_data_inf->cprocessV,mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			BlurR6_8_MT_V((unsigned char *const)mt_data_inf->src_V1,(unsigned char *const)mt_data_inf->dst_V1,
				mt_data_inf->src_pitch_V1,mt_data_inf->dst_pitch_V1,mt_data_inf->src_V_h,mt_data_inf->row_size_V1,
				mt_data_inf->cprocessV,mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			break;
			// 16 bits
		case 25 :
			BlurR2_16_MT_H((unsigned char *const)mt_data_inf->src_Y1,(unsigned char *const)mt_data_inf->dst_Y1,
				mt_data_inf->src_pitch_Y1,mt_data_inf->dst_pitch_Y1,mt_data_inf->src_Y_h,mt_data_inf->row_size_Y1,true,
				mt_data_inf->src_Y_h_min,mt_data_inf->src_Y_h_max);
			break;
		case 26 :
			BlurR2_16_MT_V((unsigned char *const)mt_data_inf->src_Y1,(unsigned char *const)mt_data_inf->dst_Y1,
				mt_data_inf->src_pitch_Y1,mt_data_inf->dst_pitch_Y1,mt_data_inf->src_Y_h,mt_data_inf->row_size_Y1,true,
				mt_data_inf->src_Y_h_min,mt_data_inf->src_Y_h_max);
			break;
		case 27 :
			BlurR6_16_MT_H((unsigned char *const)mt_data_inf->src_Y1,(unsigned char *const)mt_data_inf->dst_Y1,
				mt_data_inf->src_pitch_Y1,mt_data_inf->dst_pitch_Y1,mt_data_inf->src_Y_h,mt_data_inf->row_size_Y1,true,
				mt_data_inf->src_Y_h_min,mt_data_inf->src_Y_h_max);
			break;
		case 28 :
			BlurR6_16_MT_V((unsigned char *const)mt_data_inf->src_Y1,(unsigned char *const)mt_data_inf->dst_Y1,
				mt_data_inf->src_pitch_Y1,mt_data_inf->dst_pitch_Y1,mt_data_inf->src_Y_h,mt_data_inf->row_size_Y1,true,
				mt_data_inf->src_Y_h_min,mt_data_inf->src_Y_h_max);
			break;
		case 29 :
			BlurR2_16_MT_H((unsigned char *const)mt_data_inf->src_Y1,(unsigned char *const)mt_data_inf->dst_Y1,
				mt_data_inf->src_pitch_Y1,mt_data_inf->dst_pitch_Y1,mt_data_inf->src_Y_h,mt_data_inf->row_size_Y1,
				mt_data_inf->processH,mt_data_inf->src_Y_h_min,mt_data_inf->src_Y_h_max);
			break;
		case 30 :
			BlurR2_16_MT_V((unsigned char *const)mt_data_inf->src_Y1,(unsigned char *const)mt_data_inf->dst_Y1,
				mt_data_inf->src_pitch_Y1,mt_data_inf->dst_pitch_Y1,mt_data_inf->src_Y_h,mt_data_inf->row_size_Y1,
				mt_data_inf->processV,mt_data_inf->src_Y_h_min,mt_data_inf->src_Y_h_max);
			break;
		case 31 :
			BlurR6_16_MT_H((unsigned char *const)mt_data_inf->src_Y1,(unsigned char *const)mt_data_inf->dst_Y1,
				mt_data_inf->src_pitch_Y1,mt_data_inf->dst_pitch_Y1,mt_data_inf->src_Y_h,mt_data_inf->row_size_Y1,
				mt_data_inf->processH,mt_data_inf->src_Y_h_min,mt_data_inf->src_Y_h_max);
			break;
		case 32 :
			BlurR6_16_MT_V((unsigned char *const)mt_data_inf->src_Y1,(unsigned char *const)mt_data_inf->dst_Y1,
				mt_data_inf->src_pitch_Y1,mt_data_inf->dst_pitch_Y1,mt_data_inf->src_Y_h,mt_data_inf->row_size_Y1,
				mt_data_inf->processV,mt_data_inf->src_Y_h_min,mt_data_inf->src_Y_h_max);
			break;
		case 33 :
			BlurR2_16_MT_H((unsigned char *const)mt_data_inf->src_U1,(unsigned char *const)mt_data_inf->dst_U1,
				mt_data_inf->src_pitch_U1,mt_data_inf->dst_pitch_U1,mt_data_inf->src_U_h,mt_data_inf->row_size_U1,true,
				mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			BlurR2_16_MT_H((unsigned char *const)mt_data_inf->src_V1,(unsigned char *const)mt_data_inf->dst_V1,
				mt_data_inf->src_pitch_V1,mt_data_inf->dst_pitch_V1,mt_data_inf->src_V_h,mt_data_inf->row_size_V1,true,
				mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			break;
		case 34 :
			BlurR2_16_MT_V((unsigned char *const)mt_data_inf->src_U1,(unsigned char *const)mt_data_inf->dst_U1,
				mt_data_inf->src_pitch_U1,mt_data_inf->dst_pitch_U1,mt_data_inf->src_U_h,mt_data_inf->row_size_U1,true,
				mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			BlurR2_16_MT_V((unsigned char *const)mt_data_inf->src_V1,(unsigned char *const)mt_data_inf->dst_V1,
				mt_data_inf->src_pitch_V1,mt_data_inf->dst_pitch_V1,mt_data_inf->src_V_h,mt_data_inf->row_size_V1,true,
				mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			break;
		case 35 :
			BlurR6_16_MT_H((unsigned char *const)mt_data_inf->src_U1,(unsigned char *const)mt_data_inf->dst_U1,
				mt_data_inf->src_pitch_U1,mt_data_inf->dst_pitch_U1,mt_data_inf->src_U_h,mt_data_inf->row_size_U1,true,
				mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			BlurR6_16_MT_H((unsigned char *const)mt_data_inf->src_V1,(unsigned char *const)mt_data_inf->dst_V1,
				mt_data_inf->src_pitch_V1,mt_data_inf->dst_pitch_V1,mt_data_inf->src_V_h,mt_data_inf->row_size_V1,true,
				mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			break;
		case 36 :
			BlurR6_16_MT_V((unsigned char *const)mt_data_inf->src_U1,(unsigned char *const)mt_data_inf->dst_U1,
				mt_data_inf->src_pitch_U1,mt_data_inf->dst_pitch_U1,mt_data_inf->src_U_h,mt_data_inf->row_size_U1,true,
				mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			BlurR6_16_MT_V((unsigned char *const)mt_data_inf->src_V1,(unsigned char *const)mt_data_inf->dst_V1,
				mt_data_inf->src_pitch_V1,mt_data_inf->dst_pitch_V1,mt_data_inf->src_V_h,mt_data_inf->row_size_V1,true,
				mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			break;
		case 37 :
			BlurR2_16_MT_H((unsigned char *const)mt_data_inf->src_U1,(unsigned char *const)mt_data_inf->dst_U1,
				mt_data_inf->src_pitch_U1,mt_data_inf->dst_pitch_U1,mt_data_inf->src_U_h,mt_data_inf->row_size_U1,
				mt_data_inf->cprocessH,mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			BlurR2_16_MT_H((unsigned char *const)mt_data_inf->src_V1,(unsigned char *const)mt_data_inf->dst_V1,
				mt_data_inf->src_pitch_V1,mt_data_inf->dst_pitch_V1,mt_data_inf->src_V_h,mt_data_inf->row_size_V1,
				mt_data_inf->cprocessH,mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			break;
		case 38 :
			BlurR2_16_MT_V((unsigned char *const)mt_data_inf->src_U1,(unsigned char *const)mt_data_inf->dst_U1,
				mt_data_inf->src_pitch_U1,mt_data_inf->dst_pitch_U1,mt_data_inf->src_U_h,mt_data_inf->row_size_U1,
				mt_data_inf->cprocessV,mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			BlurR2_16_MT_V((unsigned char *const)mt_data_inf->src_V1,(unsigned char *const)mt_data_inf->dst_V1,
				mt_data_inf->src_pitch_V1,mt_data_inf->dst_pitch_V1,mt_data_inf->src_V_h,mt_data_inf->row_size_V1,
				mt_data_inf->cprocessV,mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			break;
		case 39 :
			BlurR6_16_MT_H((unsigned char *const)mt_data_inf->src_U1,(unsigned char *const)mt_data_inf->dst_U1,
				mt_data_inf->src_pitch_U1,mt_data_inf->dst_pitch_U1,mt_data_inf->src_U_h,mt_data_inf->row_size_U1,
				mt_data_inf->cprocessH,mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			BlurR6_16_MT_H((unsigned char *const)mt_data_inf->src_V1,(unsigned char *const)mt_data_inf->dst_V1,
				mt_data_inf->src_pitch_V1,mt_data_inf->dst_pitch_V1,mt_data_inf->src_V_h,mt_data_inf->row_size_V1,
				mt_data_inf->cprocessH,mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			break;
		case 40 :
			BlurR6_16_MT_V((unsigned char *const)mt_data_inf->src_U1,(unsigned char *const)mt_data_inf->dst_U1,
				mt_data_inf->src_pitch_U1,mt_data_inf->dst_pitch_U1,mt_data_inf->src_U_h,mt_data_inf->row_size_U1,
				mt_data_inf->cprocessV,mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			BlurR6_16_MT_V((unsigned char *const)mt_data_inf->src_V1,(unsigned char *const)mt_data_inf->dst_V1,
				mt_data_inf->src_pitch_V1,mt_data_inf->dst_pitch_V1,mt_data_inf->src_V_h,mt_data_inf->row_size_V1,
				mt_data_inf->cprocessV,mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			break;
		default :
			// Stages of the new functions (aWarpSharp_ext)
			if (data->f_process>=awx::FP_BASE) awx::ExtRunStage(data->f_process,mt_data_inf->ext);
			break;
	}
}


PVideoFrame aBlur::GetFrame_Ext(int n, IScriptEnvironment *env)
{
	PVideoFrame src = child->GetFrame(n, env);

	return(Ext_ProcessFrame("aBlur",ext_engine,vi,1,has_at_least_v8,grey,isAlphaChannel,src,NULL,MT_Thread,MT_Data,threads_number,UserId,sleep,env));
}


PVideoFrame __stdcall aBlur::GetFrame(int n, IScriptEnvironment *env)
{
	if (use_ext) return(GetFrame_Ext(n,env));

  PVideoFrame src = child->GetFrame(n,env);
  PVideoFrame tmp = (has_at_least_v8)?env->NewVideoFrameP(vi,&src):env->NewVideoFrame(vi,64);
  env->MakeWritable(&src);

  const int32_t src_pitch_Y = src->GetPitch(PLANAR_Y);
  const int32_t tmp_pitch_Y = tmp->GetPitch(PLANAR_Y);
  const int32_t src_pitch_U = src->GetPitch(PLANAR_U);
  const int32_t tmp_pitch_U = tmp->GetPitch(PLANAR_U);
  const int32_t src_pitch_V = src->GetPitch(PLANAR_V);
  const int32_t tmp_pitch_V = tmp->GetPitch(PLANAR_V);

  unsigned char *const wpsrc_Y = src->GetWritePtr(PLANAR_Y);
  unsigned char *const wptmp_Y= tmp->GetWritePtr(PLANAR_Y);
  unsigned char *const wpsrc_U = src->GetWritePtr(PLANAR_U);
  unsigned char *const wptmp_U= tmp->GetWritePtr(PLANAR_U);
  unsigned char *const wpsrc_V = src->GetWritePtr(PLANAR_V);
  unsigned char *const wptmp_V= tmp->GetWritePtr(PLANAR_V);

  const int32_t src_height_Y = src->GetHeight(PLANAR_Y);
  const int32_t src_height_U = src->GetHeight(PLANAR_U);
  const int32_t src_height_V = src->GetHeight(PLANAR_V);

  const int32_t src_row_size_Y = src->GetRowSize(PLANAR_Y);
  const int32_t src_row_size_U = src->GetRowSize(PLANAR_U);
  const int32_t src_row_size_V = src->GetRowSize(PLANAR_V);
 
  const int blurL=min(blur_level,blur_levelV);
  const int blurLr=max(blur_level,blur_levelV)-blurL;
  const bool processH=blur_level>blurL,processV=blur_levelV>blurL;

  const int cblurL=min(blur_levelC,blur_levelVC);
  const int cblurLr=max(blur_levelC,blur_levelVC)-cblurL;
  const bool cprocessH=blur_levelC>cblurL,cprocessV=blur_levelVC>cblurL;

  Public_MT_Data_Thread MT_ThreadGF[MAX_MT_THREADS];
  MT_Data_Info_WarpSharp MT_DataGF[MAX_MT_THREADS];

  memcpy(MT_ThreadGF,MT_Thread,sizeof(MT_Thread));
  memcpy(MT_DataGF,MT_Data,sizeof(MT_Data));

  for(uint8_t i=0; i<threads_number; i++)
	MT_ThreadGF[i].pData=MT_DataGF;

  int8_t idxPool=-1;

  if (threads_number>1)
  {
	  if ((!poolInterface->RequestThreadPool(UserId,idxPool,threads_number,MT_ThreadGF)) || (idxPool==-1))
		  env->ThrowError("aBlur: Error with the TheadPool while requesting threadpool!");
  }

  if (threads_number>1)
  {

	for(uint8_t i=0; i<threads_number; i++)
	{
		MT_DataGF[i].src_Y1=(void *)wpsrc_Y;
		MT_DataGF[i].src_pitch_Y1=src_pitch_Y;
		MT_DataGF[i].row_size_Y1=src_row_size_Y;
		MT_DataGF[i].dst_Y1=(void *)wptmp_Y;
		MT_DataGF[i].dst_pitch_Y1=tmp_pitch_Y;

		MT_DataGF[i].src_U1=(void *)wpsrc_U;
		MT_DataGF[i].src_pitch_U1=src_pitch_U;
		MT_DataGF[i].row_size_U1=src_row_size_U;
		MT_DataGF[i].dst_U1=(void *)wptmp_U;
		MT_DataGF[i].dst_pitch_U1=tmp_pitch_U;

		MT_DataGF[i].src_V1=(void *)wpsrc_V;
		MT_DataGF[i].src_pitch_V1=src_pitch_V;
		MT_DataGF[i].row_size_V1=src_row_size_V;
		MT_DataGF[i].dst_V1=(void *)wptmp_V;
		MT_DataGF[i].dst_pitch_V1=tmp_pitch_V;

		MT_DataGF[i].src_Y_h=src_height_Y;
		MT_DataGF[i].src_U_h=src_height_U;
		MT_DataGF[i].src_V_h=src_height_V;

		MT_DataGF[i].processH=processH;
		MT_DataGF[i].processV=processV;
		MT_DataGF[i].cprocessH=cprocessH;
		MT_DataGF[i].cprocessV=cprocessV;
	}

	  uint8_t f_proc;
	  const uint8_t offs_16b=(pixelsize==1) ? 0:24;

  if (chroma<5)
  {
	  f_proc=(blur_type==1) ? (1+offs_16b):(3+offs_16b);

	for (int i=0; i<blurL; i++)
	{
		for(uint8_t i=0; i<threads_number; i++)
			MT_ThreadGF[i].f_process=f_proc;
		if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);

		for(uint8_t i=0; i<threads_number; i++)
			MT_ThreadGF[i].f_process++;
		if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);
	}

	  f_proc=(blur_type==1) ? (5+offs_16b):(7+offs_16b);

	for (int i=0; i<blurLr; i++)
	{
		for(uint8_t i=0; i<threads_number; i++)
			MT_ThreadGF[i].f_process=f_proc;
		if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);

		for(uint8_t i=0; i<threads_number; i++)
			MT_ThreadGF[i].f_process++;
		if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);
	}
  }
  switch (chroma)
  {
  case 0 :
	  if (pixelsize==1)
	  {
		  SetPlane(src,PLANAR_U,0x80,vi);
		  SetPlane(src,PLANAR_V,0x80,vi);
	  }
	  else
	  {
		  SetPlane_16(src,PLANAR_U,0x80 << (bits_per_pixel-8),vi);
		  SetPlane_16(src,PLANAR_V,0x80 << (bits_per_pixel-8),vi);
	  }
    break;
  case 1 :
  case 2 :
    break;
  default :
	  f_proc=(blur_type==1) ? (9+offs_16b):(11+offs_16b);

	for (int i=0; i<cblurL; i++)
	{
		for(uint8_t i=0; i<threads_number; i++)
			MT_ThreadGF[i].f_process=f_proc;
		if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);

		for(uint8_t i=0; i<threads_number; i++)
			MT_ThreadGF[i].f_process++;
		if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);
	}

	  f_proc=(blur_type==1) ? (13+offs_16b):(15+offs_16b);

	for (int i=0; i<cblurLr; i++)
	{
		for(uint8_t i=0; i<threads_number; i++)
			MT_ThreadGF[i].f_process=f_proc;
		if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);

		for(uint8_t i=0; i<threads_number; i++)
			MT_ThreadGF[i].f_process++;
		if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);
	}
    break;
  }

	for(uint8_t i=0; i<threads_number; i++)
		MT_ThreadGF[i].f_process=0;

    poolInterface->ReleaseThreadPool(UserId,sleep,idxPool);
  }
  else
  {

  if (chroma<5)
  {
	for (int i=0; i<blurL; i++)
	{
		if (pixelsize==1)
		{
			if (blur_type==1) BlurR2_8(wpsrc_Y,wptmp_Y,src_pitch_Y,tmp_pitch_Y,src_height_Y,src_row_size_Y,true,true);
			else BlurR6_8(wpsrc_Y,wptmp_Y,src_pitch_Y,tmp_pitch_Y,src_height_Y,src_row_size_Y,true,true);
		}
		else
		{
			if (blur_type==1) BlurR2_16(wpsrc_Y,wptmp_Y,src_pitch_Y,tmp_pitch_Y,src_height_Y,src_row_size_Y,true,true);
			else BlurR6_16(wpsrc_Y,wptmp_Y,src_pitch_Y,tmp_pitch_Y,src_height_Y,src_row_size_Y,true,true);
		}
	}
	for (int i=0; i<blurLr; i++)
	{
		if (pixelsize==1)
		{
			if (blur_type==1) BlurR2_8(wpsrc_Y,wptmp_Y,src_pitch_Y,tmp_pitch_Y,src_height_Y,src_row_size_Y,processH,processV);
			else BlurR6_8(wpsrc_Y,wptmp_Y,src_pitch_Y,tmp_pitch_Y,src_height_Y,src_row_size_Y,processH,processV);
		}
		else
		{
			if (blur_type==1) BlurR2_16(wpsrc_Y,wptmp_Y,src_pitch_Y,tmp_pitch_Y,src_height_Y,src_row_size_Y,processH,processV);
			else BlurR6_16(wpsrc_Y,wptmp_Y,src_pitch_Y,tmp_pitch_Y,src_height_Y,src_row_size_Y,processH,processV);
		}
	}
  }
  switch (chroma)
  {
  case 0 :
	  if (pixelsize==1)
	  {
		  SetPlane(src,PLANAR_U,0x80,vi);
		  SetPlane(src,PLANAR_V,0x80,vi);
	  }
	  else
	  {
		  SetPlane_16(src,PLANAR_U,0x80 << (bits_per_pixel-8),vi);
		  SetPlane_16(src,PLANAR_V,0x80 << (bits_per_pixel-8),vi);
	  }
    break;
  case 1 :
  case 2 :
    break;
  default :
	for (int i=0; i<cblurL; i++)
	{
		if (pixelsize==1)
		{
			if (blur_type==1) BlurR2_8(wpsrc_U,wptmp_U,src_pitch_U,tmp_pitch_U,src_height_U,src_row_size_U,true,true);
			else BlurR6_8(wpsrc_U,wptmp_U,src_pitch_U,tmp_pitch_U,src_height_U,src_row_size_U,true,true);
		}
		else
		{
			if (blur_type==1) BlurR2_16(wpsrc_U,wptmp_U,src_pitch_U,tmp_pitch_U,src_height_U,src_row_size_U,true,true);
			else BlurR6_16(wpsrc_U,wptmp_U,src_pitch_U,tmp_pitch_U,src_height_U,src_row_size_U,true,true);
		}
	}
	for (int i=0; i<cblurLr; i++)
	{
		if (pixelsize==1)
		{
			if (blur_type==1) BlurR2_8(wpsrc_U,wptmp_U,src_pitch_U,tmp_pitch_U,src_height_U,src_row_size_U,cprocessH,cprocessV);
			else BlurR6_8(wpsrc_U,wptmp_U,src_pitch_U,tmp_pitch_U,src_height_U,src_row_size_U,cprocessH,cprocessV);
		}
		else
		{
			if (blur_type==1) BlurR2_16(wpsrc_U,wptmp_U,src_pitch_U,tmp_pitch_U,src_height_U,src_row_size_U,cprocessH,cprocessV);
			else BlurR6_16(wpsrc_U,wptmp_U,src_pitch_U,tmp_pitch_U,src_height_U,src_row_size_U,cprocessH,cprocessV);
		}
	}
	for (int i=0; i<cblurL; i++)
	{
		if (pixelsize==1)
		{
			if (blur_type==1) BlurR2_8(wpsrc_V,wptmp_V,src_pitch_V,tmp_pitch_V,src_height_V,src_row_size_V,true,true);
			else BlurR6_8(wpsrc_V,wptmp_V,src_pitch_V,tmp_pitch_V,src_height_V,src_row_size_V,true,true);
		}
		else
		{
			if (blur_type==1) BlurR2_16(wpsrc_V,wptmp_V,src_pitch_V,tmp_pitch_V,src_height_V,src_row_size_V,true,true);
			else BlurR6_16(wpsrc_V,wptmp_V,src_pitch_V,tmp_pitch_V,src_height_V,src_row_size_V,true,true);
		}
	}
	for (int i=0; i<cblurLr; i++)
	{
		if (pixelsize==1)
		{
			if (blur_type==1) BlurR2_8(wpsrc_V,wptmp_V,src_pitch_V,tmp_pitch_V,src_height_V,src_row_size_V,cprocessH,cprocessV);
			else BlurR6_8(wpsrc_V,wptmp_V,src_pitch_V,tmp_pitch_V,src_height_V,src_row_size_V,cprocessH,cprocessV);
		}
		else
		{
			if (blur_type==1) BlurR2_16(wpsrc_V,wptmp_V,src_pitch_V,tmp_pitch_V,src_height_V,src_row_size_V,cprocessH,cprocessV);
			else BlurR6_16(wpsrc_V,wptmp_V,src_pitch_V,tmp_pitch_V,src_height_V,src_row_size_V,cprocessH,cprocessV);
		}
	}
    break;
  }

  }

  return src;
}


aWarp::aWarp(PClip _child, PClip _edges, int _depth, int _chroma, int _depthC, bool _cplace_mpeg2_flag,
	int _depthV, int _depthVC,int _wmode,uint8_t _threads,bool _sleep, bool negativePrefetch,
	bool _avsp, IScriptEnvironment *env) :
    GenericVideoFilter(_child), edges(_edges), depth(_depth), chroma(_chroma), depthC(_depthC), cplace_mpeg2_flag(_cplace_mpeg2_flag),
		depthV(_depthV),depthVC(_depthVC),sleep(_sleep),threads(_threads),avsp(_avsp)
{
    const VideoInfo &vi2 = edges->GetVideoInfo();

	grey = vi.IsY();
	isRGBPfamily = vi.IsPlanarRGB() || vi.IsPlanarRGBA();
	isAlphaChannel = vi.IsYUVA() || vi.IsPlanarRGBA();

	pixelsize = (uint8_t)vi.ComponentSize(); // AVS16
	bits_per_pixel = (uint8_t)vi.BitsPerComponent();

	UserId=0;

    if (grey) chroma = 1;

	if (pixelsize>4)
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aWarp: Only 8 -> 32 bits supported");
	}
	if (!(vi.IsYUV() && vi.IsPlanar() && vi2.IsYUV() && vi2.IsPlanar()))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aWarp: Planar YUV input is required");
	}
	if ((depth<-128) || (depth>127))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aWarp: 'depth' must be -128..127");
	}
	if ((depthC<-128) || (depthC>127))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aWarp: 'depthC' must be -128..127");
	}
	if ((chroma<0) || (chroma>6))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aWarp: 'chroma' must be 0..6");
	}
	if ((depthV<-128) || (depthV>127))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aWarp: 'depthV' must be -128..127");
	}
	if ((depthVC<-128) || (depthVC>127))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aWarp: 'depthVC' must be -128..127");
	}

    if ((vi.width!=vi2.width) || (vi.height!=vi2.height))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aWarp: both sources must have the same width and height");
	}
    if (!vi.IsSameColorspace(vi2))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aWarp: both sources must have the same colorspace");
	}

	mask=0;
	wmode=_wmode;
	ext_engine=NULL;
	if ((wmode<0) || (wmode>1))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aWarp: 'wmode' must be 0,1");
	}
	use_ext=(pixelsize==4) || (wmode!=0);
	if (use_ext)
	{
		awx::Params p;

		p.kind=awx::KindWarp;
		p.depth=depth; p.depthV=depthV; p.depthC=depthC; p.depthVC=depthVC;
		p.chroma=chroma;
		p.mpeg2=cplace_mpeg2_flag;
		p.wmode=wmode;

		ext_engine=Ext_CreateEngine("aWarp",p,vi,grey,threads,env);
	}

	StaticThreadpoolF=StaticThreadpool;

	for (uint8_t i=0; i<MAX_MT_THREADS; i++)
	{
		MT_Thread[i].pClass=this;
		MT_Thread[i].f_process=0;
		MT_Thread[i].thread_Id=(uint8_t)i;
		MT_Thread[i].pFunc=StaticThreadpoolF;
	}

	const int shift_w = (!grey && vi.IsPlanar() && !isRGBPfamily) ? vi.GetPlaneWidthSubsampling(PLANAR_U) : 0;
	const int shift_h = (!grey && vi.IsPlanar() && !isRGBPfamily) ? vi.GetPlaneHeightSubsampling(PLANAR_U) : 0;

	if (vi.height<32) threads_number=1;
	else threads_number=threads;

	threads_number=CreateMTData(MT_Data,threads,threads_number,vi.width,vi.height,shift_w,shift_h);

	if (threads_number>1)
	{
		if (!poolInterface->GetUserId(UserId))
		{
			poolInterface->DeAllocateAllThreads(true);
			env->ThrowError("aWarp: Error with the TheadPool while getting UserId!");
		}
		if (!poolInterface->EnableAllowSeveral(UserId))
		{
			poolInterface->DeAllocateAllThreads(true);
			env->ThrowError("aWarp: Error with the TheadPool while allowing multiple request on UserId!");
		}
		if (negativePrefetch)
		{
			if (!poolInterface->DisableWaitonRequest(UserId))
			{
				poolInterface->DeAllocateAllThreads(true);
				env->ThrowError("aWarp: Error with the TheadPool while disabling wait on request on UserId!");
			}
		}
	}

	has_at_least_v8=true;
	try { env->CheckVersion(8); } catch (const AvisynthError&) { has_at_least_v8=false; }
}



aWarp::~aWarp()
{
	delete ext_engine;
	if (threads_number>1) poolInterface->RemoveUserId(UserId);
	if (threads>1) poolInterface->DeAllocateAllThreads(true);
}


int __stdcall aWarp::SetCacheHints(int cachehints,int frame_range)
{
  switch (cachehints)
  {
  case CACHE_GET_MTMODE :
    return MT_NICE_FILTER;
  default :
    return 0;
  }
}


void aWarp::StaticThreadpool(void *ptr)
{
	Public_MT_Data_Thread *data=(Public_MT_Data_Thread *)ptr;
	aWarp *ptrClass=(aWarp *)data->pClass;

	MT_Data_Info_WarpSharp *mt_data_inf=((MT_Data_Info_WarpSharp *)data->pData)+data->thread_Id;
	
	switch(data->f_process)
	{
		case 1 :
			Warp0_8_MT((const unsigned char*)mt_data_inf->src_Y1,(const unsigned char*)mt_data_inf->src_Y2,
				(unsigned char*)mt_data_inf->dst_Y1,
				mt_data_inf->src_pitch_Y1,mt_data_inf->src_pitch_Y2,mt_data_inf->dst_pitch_Y1,mt_data_inf->row_size_Y1,
				mt_data_inf->dst_Y_h,ptrClass->depth,ptrClass->depthV,mt_data_inf->src_Y_h_min,mt_data_inf->src_Y_h_max);
			break;
		case 2 :
			Warp0_8_MT((const unsigned char*)mt_data_inf->src_U1,(const unsigned char*)mt_data_inf->src_U2,
				(unsigned char*)mt_data_inf->dst_U2,
				mt_data_inf->src_pitch_U1,mt_data_inf->src_pitch_U2,mt_data_inf->dst_pitch_U1,mt_data_inf->row_size_U1,
				mt_data_inf->dst_U_h,ptrClass->depthC,ptrClass->depthVC,mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			Warp0_8_MT((const unsigned char*)mt_data_inf->src_V1,(const unsigned char*)mt_data_inf->src_V2,
				(unsigned char*)mt_data_inf->dst_V1,
				mt_data_inf->src_pitch_V1,mt_data_inf->src_pitch_V2,mt_data_inf->dst_pitch_V1,mt_data_inf->row_size_V1,
				mt_data_inf->dst_V_h,ptrClass->depthC,ptrClass->depthVC,mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			break;
		case 4 :
			GuideChroma_8_MT((const unsigned char*)mt_data_inf->src_Y2,(unsigned char*)mt_data_inf->dst_U1,
				mt_data_inf->src_pitch_Y2,mt_data_inf->src_pitch_U2,mt_data_inf->src_U_h,mt_data_inf->row_size_U2,
				mt_data_inf->SubW_U,mt_data_inf->SubH_U,ptrClass->cplace_mpeg2_flag,
				mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			break;
		case 5 :
			Warp0_8_MT((const unsigned char*)mt_data_inf->src_U1,(const unsigned char*)mt_data_inf->src_U2,
				(unsigned char*)mt_data_inf->dst_U2,
				mt_data_inf->src_pitch_U1,mt_data_inf->src_pitch_U2,mt_data_inf->dst_pitch_U1,mt_data_inf->row_size_U1,
				mt_data_inf->dst_U_h,ptrClass->depthC,ptrClass->depthVC,mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			Warp0_8_MT((const unsigned char*)mt_data_inf->src_V1,(const unsigned char*)mt_data_inf->src_U2,
				(unsigned char*)mt_data_inf->dst_V1,
				mt_data_inf->src_pitch_V1,mt_data_inf->src_pitch_U2,mt_data_inf->dst_pitch_V1,mt_data_inf->row_size_V1,
				mt_data_inf->dst_V_h,ptrClass->depthC,ptrClass->depthVC,mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			break;
		case 7 :
			Warp0_8_MT((const unsigned char*)mt_data_inf->src_U1,(const unsigned char*)mt_data_inf->src_Y2,
				(unsigned char*)mt_data_inf->dst_U2,
				mt_data_inf->src_pitch_U1,mt_data_inf->src_pitch_Y2,mt_data_inf->dst_pitch_U1,mt_data_inf->row_size_U1,
				mt_data_inf->dst_U_h,ptrClass->depthC,ptrClass->depthVC,mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			Warp0_8_MT((const unsigned char*)mt_data_inf->src_V1,(const unsigned char*)mt_data_inf->src_Y2,
				(unsigned char*)mt_data_inf->dst_V1,
				mt_data_inf->src_pitch_V1,mt_data_inf->src_pitch_Y2,mt_data_inf->dst_pitch_V1,mt_data_inf->row_size_V1,
				mt_data_inf->dst_V_h,ptrClass->depthC,ptrClass->depthVC,mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			break;
			// 16 bits
		case 9 :
			warp0_u16_MT((const unsigned char*)mt_data_inf->src_Y1,(const unsigned char*)mt_data_inf->src_Y2,
				(unsigned char*)mt_data_inf->dst_Y1,mt_data_inf->src_pitch_Y1,mt_data_inf->src_pitch_Y2,mt_data_inf->dst_pitch_Y1,
				mt_data_inf->row_size_Y1 >> 1,mt_data_inf->dst_Y_h,ptrClass->depth,ptrClass->depthV,ptrClass->bits_per_pixel,
				mt_data_inf->src_Y_h_min,mt_data_inf->src_Y_h_max);
			break;
		case 10 :
			warp0_u16_MT((const unsigned char*)mt_data_inf->src_U1,(const unsigned char*)mt_data_inf->src_U2,
				(unsigned char*)mt_data_inf->dst_U2,mt_data_inf->src_pitch_U1,mt_data_inf->src_pitch_U2,mt_data_inf->dst_pitch_U1,
				mt_data_inf->row_size_U1 >> 1,mt_data_inf->dst_U_h,ptrClass->depthC,ptrClass->depthVC,ptrClass->bits_per_pixel,
				mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			warp0_u16_MT((const unsigned char*)mt_data_inf->src_V1,(const unsigned char*)mt_data_inf->src_V2,
				(unsigned char*)mt_data_inf->dst_V1,mt_data_inf->src_pitch_V1,mt_data_inf->src_pitch_V2,mt_data_inf->dst_pitch_V1,
				mt_data_inf->row_size_V1 >> 1,mt_data_inf->dst_U_h,ptrClass->depthC,ptrClass->depthVC,ptrClass->bits_per_pixel,
				mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			break;
		case 12 :
			GuideChroma_16_MT((const unsigned char*)mt_data_inf->src_Y2,(unsigned char*)mt_data_inf->dst_U1,
				mt_data_inf->src_pitch_Y2,mt_data_inf->src_pitch_U2,mt_data_inf->src_U_h,mt_data_inf->row_size_U2 >> 1,
				mt_data_inf->SubW_U,mt_data_inf->SubH_U,ptrClass->cplace_mpeg2_flag,
				mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			break;
		case 13 :
			warp0_u16_MT((const unsigned char*)mt_data_inf->src_U1,(const unsigned char*)mt_data_inf->src_U2,
				(unsigned char*)mt_data_inf->dst_U2,mt_data_inf->src_pitch_U1,mt_data_inf->src_pitch_U2,mt_data_inf->dst_pitch_U1,
				mt_data_inf->row_size_U1 >> 1,mt_data_inf->dst_U_h,ptrClass->depthC,ptrClass->depthVC,ptrClass->bits_per_pixel,
				mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			warp0_u16_MT((const unsigned char*)mt_data_inf->src_V1,(const unsigned char*)mt_data_inf->src_U2,
				(unsigned char*)mt_data_inf->dst_V1,mt_data_inf->src_pitch_V1,mt_data_inf->src_pitch_U2,mt_data_inf->dst_pitch_V1,
				mt_data_inf->row_size_V1 >> 1,mt_data_inf->dst_V_h,ptrClass->depthC,ptrClass->depthVC,ptrClass->bits_per_pixel,
				mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			break;
		case 15 :
			warp0_u16_MT((const unsigned char*)mt_data_inf->src_U1,(const unsigned char*)mt_data_inf->src_Y2,
				(unsigned char*)mt_data_inf->dst_U2,mt_data_inf->src_pitch_U1,mt_data_inf->src_pitch_Y2,mt_data_inf->dst_pitch_U1,
				mt_data_inf->row_size_U1 >> 1,mt_data_inf->dst_U_h,ptrClass->depthC,ptrClass->depthVC,ptrClass->bits_per_pixel,
				mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			warp0_u16_MT((const unsigned char*)mt_data_inf->src_V1,(const unsigned char*)mt_data_inf->src_Y2,
				(unsigned char*)mt_data_inf->dst_V1,mt_data_inf->src_pitch_V1,mt_data_inf->src_pitch_Y2,mt_data_inf->dst_pitch_V1,
				mt_data_inf->row_size_V1 >> 1,mt_data_inf->dst_V_h,ptrClass->depthC,ptrClass->depthVC,ptrClass->bits_per_pixel,
				mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			break;
		default :
			// Stages of the new functions (aWarpSharp_ext)
			if (data->f_process>=awx::FP_BASE) awx::ExtRunStage(data->f_process,mt_data_inf->ext);
			break;
	}
}


PVideoFrame aWarp::GetFrame_Ext(int n, IScriptEnvironment *env)
{
	PVideoFrame src = child->GetFrame(n, env);
	PVideoFrame edge = edges->GetFrame(n, env);

	return(Ext_ProcessFrame("aWarp",ext_engine,vi,1,has_at_least_v8,grey,isAlphaChannel,src,&edge,MT_Thread,MT_Data,threads_number,UserId,sleep,env));
}


PVideoFrame __stdcall aWarp::GetFrame(int n, IScriptEnvironment *env)
{
	if (use_ext) return(GetFrame_Ext(n,env));

  PVideoFrame src = child->GetFrame(n, env);
  PVideoFrame edg = edges->GetFrame(n, env);
  PVideoFrame dst = (has_at_least_v8)?env->NewVideoFrameP(vi,&src):env->NewVideoFrame(vi,64);

  const int32_t src_pitch_Y = src->GetPitch(PLANAR_Y);
  const int32_t edg_pitch_Y = edg->GetPitch(PLANAR_Y);
  const int32_t dst_pitch_Y = dst->GetPitch(PLANAR_Y);
  const int32_t src_pitch_U = src->GetPitch(PLANAR_U);
  int32_t edg_pitch_U = edg->GetPitch(PLANAR_U);
  const int32_t dst_pitch_U = dst->GetPitch(PLANAR_U);
  const int32_t src_pitch_V = src->GetPitch(PLANAR_V);
  const int32_t edg_pitch_V = edg->GetPitch(PLANAR_V);
  const int32_t dst_pitch_V = dst->GetPitch(PLANAR_V);

  const unsigned char *psrc_Y = src->GetReadPtr(PLANAR_Y);
  const unsigned char *pedg_Y = edg->GetReadPtr(PLANAR_Y);
  unsigned char *pdst_Y = dst->GetWritePtr(PLANAR_Y);

  const unsigned char *psrc_U = src->GetReadPtr(PLANAR_U);
  const unsigned char *pedg_U = edg->GetReadPtr(PLANAR_U);
  unsigned char *dpedg_U = edg->GetWritePtr(PLANAR_U);
  unsigned char *pdst_U = dst->GetWritePtr(PLANAR_U);

  const unsigned char *psrc_V = src->GetReadPtr(PLANAR_V);
  const unsigned char *pedg_V = edg->GetReadPtr(PLANAR_V);
  unsigned char *pdst_V = dst->GetWritePtr(PLANAR_V);

  const int SubH_U = vi.IsY() ? 0:vi.GetPlaneHeightSubsampling(PLANAR_U);
  const int SubW_U = vi.IsY() ? 0:vi.GetPlaneWidthSubsampling(PLANAR_U);

  const int32_t dst_height_Y = dst->GetHeight(PLANAR_Y);
  const int32_t dst_height_U = dst->GetHeight(PLANAR_U);
  const int32_t dst_height_V = dst->GetHeight(PLANAR_V);
  const int32_t dst_row_size_Y = dst->GetRowSize(PLANAR_Y);
  const int32_t dst_row_size_U = dst->GetRowSize(PLANAR_U);
  const int32_t dst_row_size_V = dst->GetRowSize(PLANAR_V);

  const int32_t edg_height_UV = edg->GetHeight(PLANAR_U);
  const int32_t edg_width_UV = edg->GetRowSize(PLANAR_U);

  Public_MT_Data_Thread MT_ThreadGF[MAX_MT_THREADS];
  MT_Data_Info_WarpSharp MT_DataGF[MAX_MT_THREADS];

  memcpy(MT_ThreadGF,MT_Thread,sizeof(MT_Thread));
  memcpy(MT_DataGF,MT_Data,sizeof(MT_Data));

  for(uint8_t i=0; i<threads_number; i++)
	MT_ThreadGF[i].pData=(void *)MT_DataGF;

  int8_t idxPool=-1;

  if (threads_number>1)
  {
	  if ((!poolInterface->RequestThreadPool(UserId,idxPool,threads_number,MT_ThreadGF)) || (idxPool==-1))
		  env->ThrowError("aWarp: Error with the TheadPool while requesting threadpool!");
  }

  if (threads_number>1)
  {

	for(uint8_t i=0; i<threads_number; i++)
	{
		MT_DataGF[i].src_Y1=(void *)psrc_Y;
		MT_DataGF[i].src_Y2=(void *)pedg_Y;
		MT_DataGF[i].src_pitch_Y1=src_pitch_Y;
		MT_DataGF[i].src_pitch_Y2=edg_pitch_Y;
		MT_DataGF[i].row_size_Y1=dst_row_size_Y;
		MT_DataGF[i].dst_Y1=(void *)pdst_Y;
		MT_DataGF[i].dst_pitch_Y1=dst_pitch_Y;

		MT_DataGF[i].src_U1=(void *)psrc_U;
		MT_DataGF[i].src_U2=(void *)pedg_U;
		MT_DataGF[i].src_pitch_U1=src_pitch_U;
		MT_DataGF[i].src_pitch_U2=edg_pitch_U;
		MT_DataGF[i].row_size_U1=dst_row_size_U;
		MT_DataGF[i].row_size_U2=edg_width_UV;
		MT_DataGF[i].dst_U1=(void *)dpedg_U;
		MT_DataGF[i].dst_U2=(void *)pdst_U;
		MT_DataGF[i].dst_pitch_U1=dst_pitch_U;

		MT_DataGF[i].src_V1=(void *)psrc_V;
		MT_DataGF[i].src_V2=(void *)pedg_V;
		MT_DataGF[i].src_pitch_V1=src_pitch_V;
		MT_DataGF[i].src_pitch_V2=edg_pitch_V;
		MT_DataGF[i].row_size_V1=dst_row_size_V;
		MT_DataGF[i].dst_V1=(void *)pdst_V;
		MT_DataGF[i].dst_pitch_V1=dst_pitch_V;

		MT_DataGF[i].src_U_h=edg_height_UV;
		MT_DataGF[i].dst_Y_h=dst_height_Y;
		MT_DataGF[i].dst_U_h=dst_height_U;
		MT_DataGF[i].dst_V_h=dst_height_V;

		MT_DataGF[i].SubW_U=SubW_U;
		MT_DataGF[i].SubH_U=SubH_U;
	}

	uint8_t f_proc;
	const uint8_t offs_16b=(pixelsize==1) ? 0:8;

  if ((chroma<5) && ((depth!=0) || (depthV!=0)))
  {
	  f_proc=1+offs_16b;

	  for(uint8_t i=0; i<threads_number; i++)
		  MT_ThreadGF[i].f_process=f_proc;
	  if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);
  }
  else
    CopyPlane(src,dst,PLANAR_Y,vi);

  switch (chroma)
  {
  case 0 :
	  if (pixelsize==1)
	  {
		  SetPlane(dst,PLANAR_U,0x80,vi);
		  SetPlane(dst,PLANAR_V,0x80,vi);
	  }
	  else
	  {
		  SetPlane_16(dst,PLANAR_U,0x80 << (bits_per_pixel-8),vi);
		  SetPlane_16(dst,PLANAR_V,0x80 << (bits_per_pixel-8),vi);
	  }
    break;
  case 1 : break;
  case 2 :
    CopyPlane(src,dst,PLANAR_U,vi);
    CopyPlane(src,dst,PLANAR_V,vi);
    break;
  case 3 :
  case 5 :
	  if ((depthC!=0) || (depthVC!=0))
	  {
		  f_proc=2+offs_16b;

		  for(uint8_t i=0; i<threads_number; i++)
			  MT_ThreadGF[i].f_process=f_proc;
		  if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);
	  }
	  else
	  {
			CopyPlane(src,dst,PLANAR_U,vi);
			CopyPlane(src,dst,PLANAR_V,vi);
	  }
    break;
  case 4 :
  case 6 :
	   if ((depthC!=0) || (depthVC!=0))
	   {
    if (!vi.Is444())
    {
	  if (!GuideChroma_Test(SubW_U,SubH_U)) env->ThrowError("aWarp: Unsuported colorspace");

      if (edg->IsWritable())
	  {
		  f_proc=4+offs_16b;

		  for(uint8_t i=0; i<threads_number; i++)
			  MT_ThreadGF[i].f_process=f_proc;
		  if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);
	  }
      else
      {
        PVideoFrame tmp = env->NewVideoFrame(vi,64);

		unsigned char *dptmp_U = tmp->GetWritePtr(PLANAR_U);

		edg_pitch_U = tmp->GetPitch(PLANAR_U);
		pedg_U = tmp->GetReadPtr(PLANAR_U);
		
		f_proc=4+offs_16b;

		for(uint8_t i=0; i<threads_number; i++)
		{
			MT_ThreadGF[i].f_process=f_proc;

			MT_DataGF[i].dst_U1=(void *)dptmp_U;
			MT_DataGF[i].src_U2=(void *)pedg_U;
			MT_DataGF[i].src_pitch_U2=edg_pitch_U;
		}
		if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);
      }

	  f_proc=5+offs_16b;

	  for(uint8_t i=0; i<threads_number; i++)
		  MT_ThreadGF[i].f_process=f_proc;
	  if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);
    }
    else
    {
	  f_proc=7+offs_16b;

	  for(uint8_t i=0; i<threads_number; i++)
		  MT_ThreadGF[i].f_process=f_proc;
	  if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);
    }
	   }
	   else
	   {
		    CopyPlane(src,dst,PLANAR_U,vi);
			CopyPlane(src,dst,PLANAR_V,vi);
	   }
    break;
  default : break;
  }

	for(uint8_t i=0; i<threads_number; i++)
		MT_ThreadGF[i].f_process=0;

    poolInterface->ReleaseThreadPool(UserId,sleep,idxPool);
  }
  else
  {

  if ((chroma<5) && ((depth!=0) || (depthV!=0)))
  {
	  if (pixelsize==1)
		  Warp0_8(psrc_Y,pedg_Y,pdst_Y,src_pitch_Y,edg_pitch_Y,dst_pitch_Y,dst_row_size_Y,dst_height_Y,depth,depthV);
	  else
		  warp0_u16(psrc_Y,pedg_Y,pdst_Y,src_pitch_Y,edg_pitch_Y,dst_pitch_Y,dst_row_size_Y >> 1,dst_height_Y,depth,depthV,bits_per_pixel);
  }
  else
    CopyPlane(src,dst,PLANAR_Y,vi);

  switch (chroma)
  {
  case 0 :
	  if (pixelsize==1)
	  {
		  SetPlane(dst,PLANAR_U,0x80,vi);
		  SetPlane(dst,PLANAR_V,0x80,vi);
	  }
	  else
	  {
		  SetPlane_16(dst,PLANAR_U,0x80 << (bits_per_pixel-8),vi);
		  SetPlane_16(dst,PLANAR_V,0x80 << (bits_per_pixel-8),vi);
	  }
    break;
  case 1 : break;
  case 2 :
    CopyPlane(src,dst,PLANAR_U,vi);
    CopyPlane(src,dst,PLANAR_V,vi);
    break;
  case 3 :
  case 5 :
	  if ((depthC!=0) || (depthVC!=0))
	  {
		  if (pixelsize==1)
		  {
			  Warp0_8(psrc_U,pedg_U,pdst_U,src_pitch_U,edg_pitch_U,dst_pitch_U,dst_row_size_U,dst_height_U,depthC,depthVC);
			  Warp0_8(psrc_V,pedg_V,pdst_V,src_pitch_V,edg_pitch_V,dst_pitch_V,dst_row_size_V,dst_height_V,depthC,depthVC);
		  }
		  else
		  {
			  warp0_u16(psrc_U,pedg_U,pdst_U,src_pitch_U,edg_pitch_U,dst_pitch_U,dst_row_size_U >> 1,dst_height_U,
				  depthC,depthVC,bits_per_pixel);
			  warp0_u16(psrc_V,pedg_V,pdst_V,src_pitch_V,edg_pitch_V,dst_pitch_V,dst_row_size_V >> 1,dst_height_V,
				  depthC,depthVC,bits_per_pixel);
		  }
	  }
	  else
	  {
			CopyPlane(src,dst,PLANAR_U,vi);
			CopyPlane(src,dst,PLANAR_V,vi);
	  }
    break;
  case 4 :
  case 6 :
	   if ((depthC!=0) || (depthVC!=0))
	   {
    if (!vi.Is444())
    {
      if (edg->IsWritable())
	  {
		  const bool TestC = (pixelsize==1) ? GuideChroma_8(pedg_Y,dpedg_U,edg_pitch_Y,edg_pitch_U,edg_height_UV,edg_width_UV,SubW_U,
			  SubH_U,cplace_mpeg2_flag):GuideChroma_16(pedg_Y,dpedg_U,edg_pitch_Y,edg_pitch_U,edg_height_UV,edg_width_UV >> 1,SubW_U,
			  SubH_U,cplace_mpeg2_flag);

		  if (!TestC) env->ThrowError("aWarp: Unsuported colorspace");
	  }
      else
      {
        PVideoFrame tmp = env->NewVideoFrame(vi,64);

		const int32_t tmp_pitch_U = tmp->GetPitch(PLANAR_U);
		unsigned char *dptmp_U = tmp->GetWritePtr(PLANAR_U);
		const int32_t tmp_height_UV = tmp->GetHeight(PLANAR_U);
		const int32_t tmp_width_UV = tmp->GetRowSize(PLANAR_U);

		const bool TestC = (pixelsize==1) ? GuideChroma_8(pedg_Y,dptmp_U,edg_pitch_Y,tmp_pitch_U,tmp_height_UV,tmp_width_UV,SubW_U,
			SubH_U,cplace_mpeg2_flag):GuideChroma_16(pedg_Y,dptmp_U,edg_pitch_Y,tmp_pitch_U,tmp_height_UV,tmp_width_UV >> 1,SubW_U,
			SubH_U,cplace_mpeg2_flag);

		if (!TestC) env->ThrowError("aWarp: Unsuported colorspace");

		pedg_U = tmp->GetReadPtr(PLANAR_U);
		edg_pitch_U = tmp_pitch_U;
      }
	  if (pixelsize==1)
	  {
		  Warp0_8(psrc_U,pedg_U,pdst_U,src_pitch_U,edg_pitch_U,dst_pitch_U,dst_row_size_U,dst_height_U,depthC,depthVC);
		  Warp0_8(psrc_V,pedg_U,pdst_V,src_pitch_V,edg_pitch_U,dst_pitch_V,dst_row_size_V,dst_height_V,depthC,depthVC);
	  }
	  else
	  {
		  warp0_u16(psrc_U,pedg_U,pdst_U,src_pitch_U,edg_pitch_U,dst_pitch_U,dst_row_size_U >> 1,dst_height_U,
			  depthC,depthVC,bits_per_pixel);
		  warp0_u16(psrc_V,pedg_U,pdst_V,src_pitch_V,edg_pitch_U,dst_pitch_V,dst_row_size_V >> 1,dst_height_V,
			  depthC,depthVC,bits_per_pixel);
	  }
    }
    else
    {
		if (pixelsize==1)
		{
			Warp0_8(psrc_U,pedg_Y,pdst_U,src_pitch_U,edg_pitch_Y,dst_pitch_U,dst_row_size_U,dst_height_U,depthC,depthVC);
			Warp0_8(psrc_V,pedg_Y,pdst_V,src_pitch_V,edg_pitch_Y,dst_pitch_V,dst_row_size_V,dst_height_V,depthC,depthVC);
		}
		else
		{
			warp0_u16(psrc_U,pedg_Y,pdst_U,src_pitch_U,edg_pitch_Y,dst_pitch_U,dst_row_size_U >> 1,dst_height_U,
				depthC,depthVC,bits_per_pixel);
			warp0_u16(psrc_V,pedg_Y,pdst_V,src_pitch_V,edg_pitch_Y,dst_pitch_V,dst_row_size_V >> 1,dst_height_V,
				depthC,depthVC,bits_per_pixel);
		}
    }
	   }
	   else
	   {
		    CopyPlane(src,dst,PLANAR_U,vi);
			CopyPlane(src,dst,PLANAR_V,vi);
	   }
    break;
  default : break;
  }

  }

  return dst;
}


aWarp4::aWarp4(PClip _child, PClip _edges, int _depth, int _chroma, int _depthC, bool _cplace_mpeg2_flag,
	int _depthV, int _depthVC,uint8_t _threads,bool _sleep, bool negativePrefetch,
	bool _avsp, IScriptEnvironment *env) :
    GenericVideoFilter(_child), edges(_edges), depth(_depth), chroma(_chroma), depthC(_depthC), cplace_mpeg2_flag(_cplace_mpeg2_flag),
		depthV(_depthV),depthVC(_depthVC),sleep(_sleep),threads(_threads),avsp(_avsp)
{
    const VideoInfo &vi2 = edges->GetVideoInfo();

	grey = vi.IsY();
	isRGBPfamily = vi.IsPlanarRGB() || vi.IsPlanarRGBA();
	isAlphaChannel = vi.IsYUVA() || vi.IsPlanarRGBA();

	pixelsize = (uint8_t)vi.ComponentSize(); // AVS16
	bits_per_pixel = (uint8_t)vi.BitsPerComponent();

	UserId=0;

    if (grey) chroma = 1;

	if (pixelsize>4)
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aWarp4: Only 8 -> 32 bits supported");
	}
	if (!(vi.IsYUV() && vi.IsPlanar() && vi2.IsYUV() && vi2.IsPlanar()))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aWarp4: Planar YUV input is required");
	}
	if ((depth<-128) || (depth>127))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aWarp4: 'depth' must be -128..127");
	}
	if ((depthC<-128) || (depthC>127))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aWarp4: 'depthC' must be -128..127");
	}
	if ((chroma<0) || (chroma>6))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aWarp4: 'chroma' must be 0..6");
	}
	if ((depthV<-128) || (depthV>127))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aWarp4: 'depthV' must be -128..127");
	}
	if ((depthVC<-128) || (depthVC>127))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aWarp4: 'depthVC' must be -128..127");
	}

    if ((vi.width!=(vi2.width<<2)) || (vi.height!=(vi2.height<<2)))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aWarp4: first source must be excatly 4 times width and height of second source");
	}

	if (!vi.IsSameColorspace(vi2))
	{
		if (threads>1) poolInterface->DeAllocateAllThreads(true);
		env->ThrowError("aWarp4: both sources must have the colorspace");
	}

    vi=vi2;

	mask=0;
	wmode=0;
	ext_engine=NULL;
	use_ext=(pixelsize==4);
	if (use_ext)
	{
		awx::Params p;

		p.kind=awx::KindWarp4;
		p.depth=depth; p.depthV=depthV; p.depthC=depthC; p.depthVC=depthVC;
		p.chroma=chroma;
		p.mpeg2=cplace_mpeg2_flag;

		ext_engine=Ext_CreateEngine("aWarp4",p,vi,grey,threads,env);
	}

	StaticThreadpoolF=StaticThreadpool;

	for (uint8_t i=0; i<MAX_MT_THREADS; i++)
	{
		MT_Thread[i].pClass=this;
		MT_Thread[i].f_process=0;
		MT_Thread[i].thread_Id=(uint8_t)i;
		MT_Thread[i].pFunc=StaticThreadpoolF;
	}

	const int shift_w = (!grey && vi.IsPlanar() && !isRGBPfamily) ? vi.GetPlaneWidthSubsampling(PLANAR_U) : 0;
	const int shift_h = (!grey && vi.IsPlanar() && !isRGBPfamily) ? vi.GetPlaneHeightSubsampling(PLANAR_U) : 0;

	if (vi.height<32) threads_number=1;
	else threads_number=threads;

	threads_number=CreateMTData(MT_Data,threads,threads_number,vi.width,vi.height,shift_w,shift_h);

	if (threads_number>1)
	{
		if (!poolInterface->GetUserId(UserId))
		{
			poolInterface->DeAllocateAllThreads(true);
			env->ThrowError("aWarp4: Error with the TheadPool while getting UserId!");
		}
		if (!poolInterface->EnableAllowSeveral(UserId))
		{
			poolInterface->DeAllocateAllThreads(true);
			env->ThrowError("aWarp4: Error with the TheadPool while allowing multiple request on UserId!");
		}
		if (negativePrefetch)
		{
			if (!poolInterface->DisableWaitonRequest(UserId))
			{
				poolInterface->DeAllocateAllThreads(true);
				env->ThrowError("aWarp4: Error with the TheadPool while disabling wait on request on UserId!");
			}
		}
	}

	has_at_least_v8=true;
	try { env->CheckVersion(8); } catch (const AvisynthError&) { has_at_least_v8=false; }
}


aWarp4::~aWarp4()
{
	delete ext_engine;
	if (threads_number>1) poolInterface->RemoveUserId(UserId);
	if (threads>1) poolInterface->DeAllocateAllThreads(true);
}


int __stdcall aWarp4::SetCacheHints(int cachehints,int frame_range)
{
  switch (cachehints)
  {
  case CACHE_GET_MTMODE :
    return MT_NICE_FILTER;
  default :
    return 0;
  }
}


void aWarp4::StaticThreadpool(void *ptr)
{
	Public_MT_Data_Thread *data=(Public_MT_Data_Thread *)ptr;
	aWarp4 *ptrClass=(aWarp4 *)data->pClass;

	MT_Data_Info_WarpSharp *mt_data_inf=((MT_Data_Info_WarpSharp *)data->pData)+data->thread_Id;
	
	switch(data->f_process)
	{
		case 1 :
			Warp2_8_MT((const unsigned char*)mt_data_inf->src_Y1,(const unsigned char*)mt_data_inf->src_Y2,
				(unsigned char*)mt_data_inf->dst_Y1,
				mt_data_inf->src_pitch_Y1,mt_data_inf->src_pitch_Y2,mt_data_inf->dst_pitch_Y1,mt_data_inf->row_size_Y1,
				mt_data_inf->dst_Y_h,ptrClass->depth,ptrClass->depthV,mt_data_inf->src_Y_h_min,mt_data_inf->src_Y_h_max);
			break;
		case 2 :
			Warp2_8_MT((const unsigned char*)mt_data_inf->src_U1,(const unsigned char*)mt_data_inf->src_U2,
				(unsigned char*)mt_data_inf->dst_U2,
				mt_data_inf->src_pitch_U1,mt_data_inf->src_pitch_U2,mt_data_inf->dst_pitch_U1,mt_data_inf->row_size_U1,
				mt_data_inf->dst_U_h,ptrClass->depthC,ptrClass->depthVC,mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			Warp2_8_MT((const unsigned char*)mt_data_inf->src_V1,(const unsigned char*)mt_data_inf->src_V2,
				(unsigned char*)mt_data_inf->dst_V1,
				mt_data_inf->src_pitch_V1,mt_data_inf->src_pitch_V2,mt_data_inf->dst_pitch_V1,mt_data_inf->row_size_V1,
				mt_data_inf->dst_U_h,ptrClass->depthC,ptrClass->depthVC,mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			break;
		case 4 :
			GuideChroma_8_MT((const unsigned char*)mt_data_inf->src_Y2,(unsigned char*)mt_data_inf->dst_U1,
				mt_data_inf->src_pitch_Y2,mt_data_inf->src_pitch_U2,mt_data_inf->src_U_h,mt_data_inf->row_size_U2,
				mt_data_inf->SubW_U,mt_data_inf->SubH_U,ptrClass->cplace_mpeg2_flag,
				mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			break;
		case 5 :
			Warp2_8_MT((const unsigned char*)mt_data_inf->src_U1,(const unsigned char*)mt_data_inf->src_U2,
				(unsigned char*)mt_data_inf->dst_U2,
				mt_data_inf->src_pitch_U1,mt_data_inf->src_pitch_U2,mt_data_inf->dst_pitch_U1,mt_data_inf->row_size_U1,
				mt_data_inf->dst_U_h,ptrClass->depthC,ptrClass->depthVC,mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			Warp2_8_MT((const unsigned char*)mt_data_inf->src_V1,(const unsigned char*)mt_data_inf->src_U2,
				(unsigned char*)mt_data_inf->dst_V1,
				mt_data_inf->src_pitch_V1,mt_data_inf->src_pitch_U2,mt_data_inf->dst_pitch_V1,mt_data_inf->row_size_V1,
				mt_data_inf->dst_V_h,ptrClass->depthC,ptrClass->depthVC,mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			break;
		case 7 :
			Warp2_8_MT((const unsigned char*)mt_data_inf->src_U1,(const unsigned char*)mt_data_inf->src_Y2,
				(unsigned char*)mt_data_inf->dst_U2,
				mt_data_inf->src_pitch_U1,mt_data_inf->src_pitch_Y2,mt_data_inf->dst_pitch_U1,mt_data_inf->row_size_U1,
				mt_data_inf->dst_U_h,ptrClass->depthC,ptrClass->depthVC,mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			Warp2_8_MT((const unsigned char*)mt_data_inf->src_V1,(const unsigned char*)mt_data_inf->src_Y2,
				(unsigned char*)mt_data_inf->dst_V1,
				mt_data_inf->src_pitch_V1,mt_data_inf->src_pitch_Y2,mt_data_inf->dst_pitch_V1,mt_data_inf->row_size_V1,
				mt_data_inf->dst_V_h,ptrClass->depthC,ptrClass->depthVC,mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			break;
			// 16 bits
		case 9 :
			warp2_u16_MT((const unsigned char*)mt_data_inf->src_Y1,(const unsigned char*)mt_data_inf->src_Y2,
				(unsigned char*)mt_data_inf->dst_Y1,mt_data_inf->src_pitch_Y1,mt_data_inf->src_pitch_Y2,mt_data_inf->dst_pitch_Y1,
				mt_data_inf->row_size_Y1 >> 1,mt_data_inf->dst_Y_h,ptrClass->depth,ptrClass->depthV,ptrClass->bits_per_pixel,
				mt_data_inf->src_Y_h_min,mt_data_inf->src_Y_h_max);
			break;
		case 10 :
			warp2_u16_MT((const unsigned char*)mt_data_inf->src_U1,(const unsigned char*)mt_data_inf->src_U2,
				(unsigned char*)mt_data_inf->dst_U2,mt_data_inf->src_pitch_U1,mt_data_inf->src_pitch_U2,mt_data_inf->dst_pitch_U1,
				mt_data_inf->row_size_U1 >> 1,mt_data_inf->dst_U_h,ptrClass->depthC,ptrClass->depthVC,ptrClass->bits_per_pixel,
				mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			warp2_u16_MT((const unsigned char*)mt_data_inf->src_V1,(const unsigned char*)mt_data_inf->src_V2,
				(unsigned char*)mt_data_inf->dst_V1,mt_data_inf->src_pitch_V1,mt_data_inf->src_pitch_V2,mt_data_inf->dst_pitch_V1,
				mt_data_inf->row_size_V1 >> 1,mt_data_inf->dst_U_h,ptrClass->depthC,ptrClass->depthVC,ptrClass->bits_per_pixel,
				mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			break;
		case 12 :
			GuideChroma_16_MT((const unsigned char*)mt_data_inf->src_Y2,(unsigned char*)mt_data_inf->dst_U1,
				mt_data_inf->src_pitch_Y2,mt_data_inf->src_pitch_U2,mt_data_inf->src_U_h,mt_data_inf->row_size_U2 >> 1,
				mt_data_inf->SubW_U,mt_data_inf->SubH_U,ptrClass->cplace_mpeg2_flag,
				mt_data_inf->dst_UV_h_min,mt_data_inf->dst_UV_h_max);
			break;
		case 13 :
			warp2_u16_MT((const unsigned char*)mt_data_inf->src_U1,(const unsigned char*)mt_data_inf->src_U2,
				(unsigned char*)mt_data_inf->dst_U2,mt_data_inf->src_pitch_U1,mt_data_inf->src_pitch_U2,mt_data_inf->dst_pitch_U1,
				mt_data_inf->row_size_U1 >> 1,mt_data_inf->dst_U_h,ptrClass->depthC,ptrClass->depthVC,ptrClass->bits_per_pixel,
				mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			warp2_u16_MT((const unsigned char*)mt_data_inf->src_V1,(const unsigned char*)mt_data_inf->src_U2,
				(unsigned char*)mt_data_inf->dst_V1,mt_data_inf->src_pitch_V1,mt_data_inf->src_pitch_U2,mt_data_inf->dst_pitch_V1,
				mt_data_inf->row_size_V1 >> 1,mt_data_inf->dst_V_h,ptrClass->depthC,ptrClass->depthVC,ptrClass->bits_per_pixel,
				mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			break;
		case 15 :
			warp2_u16_MT((const unsigned char*)mt_data_inf->src_U1,(const unsigned char*)mt_data_inf->src_Y2,
				(unsigned char*)mt_data_inf->dst_U2,mt_data_inf->src_pitch_U1,mt_data_inf->src_pitch_Y2,mt_data_inf->dst_pitch_U1,
				mt_data_inf->row_size_U1 >> 1,mt_data_inf->dst_U_h,ptrClass->depthC,ptrClass->depthVC,ptrClass->bits_per_pixel,
				mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			warp2_u16_MT((const unsigned char*)mt_data_inf->src_V1,(const unsigned char*)mt_data_inf->src_Y2,
				(unsigned char*)mt_data_inf->dst_V1,mt_data_inf->src_pitch_V1,mt_data_inf->src_pitch_Y2,mt_data_inf->dst_pitch_V1,
				mt_data_inf->row_size_V1 >> 1,mt_data_inf->dst_V_h,ptrClass->depthC,ptrClass->depthVC,ptrClass->bits_per_pixel,
				mt_data_inf->src_UV_h_min,mt_data_inf->src_UV_h_max);
			break;
		default :
			// Stages of the new functions (aWarpSharp_ext)
			if (data->f_process>=awx::FP_BASE) awx::ExtRunStage(data->f_process,mt_data_inf->ext);
			break;
	}
}


PVideoFrame aWarp4::GetFrame_Ext(int n, IScriptEnvironment *env)
{
	PVideoFrame src = child->GetFrame(n, env);
	PVideoFrame edge = edges->GetFrame(n, env);

	return(Ext_ProcessFrame("aWarp4",ext_engine,vi,4,has_at_least_v8,grey,isAlphaChannel,src,&edge,MT_Thread,MT_Data,threads_number,UserId,sleep,env));
}


PVideoFrame __stdcall aWarp4::GetFrame(int n, IScriptEnvironment *env)
{
	if (use_ext) return(GetFrame_Ext(n,env));

  PVideoFrame src = child->GetFrame(n, env);
  PVideoFrame edg = edges->GetFrame(n, env);
  PVideoFrame dst = (has_at_least_v8)?env->NewVideoFrameP(vi,&src):env->NewVideoFrame(vi,64);

  const int32_t src_pitch_Y = src->GetPitch(PLANAR_Y);
  const int32_t edg_pitch_Y = edg->GetPitch(PLANAR_Y);
  const int32_t dst_pitch_Y = dst->GetPitch(PLANAR_Y);
  const int32_t src_pitch_U = src->GetPitch(PLANAR_U);
  int32_t edg_pitch_U = edg->GetPitch(PLANAR_U);
  const int32_t dst_pitch_U = dst->GetPitch(PLANAR_U);
  const int32_t src_pitch_V = src->GetPitch(PLANAR_V);
  const int32_t edg_pitch_V = edg->GetPitch(PLANAR_V);
  const int32_t dst_pitch_V = dst->GetPitch(PLANAR_V);

  const unsigned char *psrc_Y = src->GetReadPtr(PLANAR_Y);
  const unsigned char *pedg_Y = edg->GetReadPtr(PLANAR_Y);
  unsigned char *pdst_Y = dst->GetWritePtr(PLANAR_Y);

  const unsigned char *psrc_U = src->GetReadPtr(PLANAR_U);
  const unsigned char *pedg_U = edg->GetReadPtr(PLANAR_U);
  unsigned char *dpedg_U = edg->GetWritePtr(PLANAR_U);
  unsigned char *pdst_U = dst->GetWritePtr(PLANAR_U);

  const unsigned char *psrc_V = src->GetReadPtr(PLANAR_V);
  const unsigned char *pedg_V = edg->GetReadPtr(PLANAR_V);
  unsigned char *pdst_V = dst->GetWritePtr(PLANAR_V);

  const int SubH_U = vi.IsY() ? 0:vi.GetPlaneHeightSubsampling(PLANAR_U);
  const int SubW_U = vi.IsY() ? 0:vi.GetPlaneWidthSubsampling(PLANAR_U);

  const int32_t dst_height_Y = dst->GetHeight(PLANAR_Y);
  const int32_t dst_height_U = dst->GetHeight(PLANAR_U);
  const int32_t dst_height_V = dst->GetHeight(PLANAR_V);

  const int32_t dst_row_size_Y = dst->GetRowSize(PLANAR_Y);
  const int32_t dst_row_size_U = dst->GetRowSize(PLANAR_U);
  const int32_t dst_row_size_V = dst->GetRowSize(PLANAR_V);

  const int32_t edg_height_UV = edg->GetHeight(PLANAR_U);
  const int32_t edg_width_UV = edg->GetRowSize(PLANAR_U);

  Public_MT_Data_Thread MT_ThreadGF[MAX_MT_THREADS];
  MT_Data_Info_WarpSharp MT_DataGF[MAX_MT_THREADS];

  memcpy(MT_ThreadGF,MT_Thread,sizeof(MT_Thread));
  memcpy(MT_DataGF,MT_Data,sizeof(MT_Data));

  for(uint8_t i=0; i<threads_number; i++)
	MT_ThreadGF[i].pData=MT_DataGF;

  int8_t idxPool=-1;

  if (threads_number>1)
  {
	  if ((!poolInterface->RequestThreadPool(UserId,idxPool,threads_number,MT_ThreadGF)) || (idxPool==-1))
		  env->ThrowError("aWarp4: Error with the TheadPool while requesting threadpool!");
  }

  if (threads_number>1)
  {

	for(uint8_t i=0; i<threads_number; i++)
	{
		MT_DataGF[i].src_Y1=(void *)psrc_Y;
		MT_DataGF[i].src_Y2=(void *)pedg_Y;
		MT_DataGF[i].src_pitch_Y1=src_pitch_Y;
		MT_DataGF[i].src_pitch_Y2=edg_pitch_Y;
		MT_DataGF[i].row_size_Y1=dst_row_size_Y;
		MT_DataGF[i].dst_Y1=(void *)pdst_Y;
		MT_DataGF[i].dst_pitch_Y1=dst_pitch_Y;

		MT_DataGF[i].src_U1=(void *)psrc_U;
		MT_DataGF[i].src_U2=(void *)pedg_U;
		MT_DataGF[i].src_pitch_U1=src_pitch_U;
		MT_DataGF[i].src_pitch_U2=edg_pitch_U;
		MT_DataGF[i].row_size_U1=dst_row_size_U;
		MT_DataGF[i].row_size_U2=edg_width_UV;
		MT_DataGF[i].dst_U1=(void *)dpedg_U;
		MT_DataGF[i].dst_U2=(void *)pdst_U;
		MT_DataGF[i].dst_pitch_U1=dst_pitch_U;

		MT_DataGF[i].src_V1=(void *)psrc_V;
		MT_DataGF[i].src_V2=(void *)pedg_V;
		MT_DataGF[i].src_pitch_V1=src_pitch_V;
		MT_DataGF[i].src_pitch_V2=edg_pitch_V;
		MT_DataGF[i].row_size_V1=dst_row_size_V;
		MT_DataGF[i].dst_V1=(void *)pdst_V;
		MT_DataGF[i].dst_pitch_V1=dst_pitch_V;

		MT_DataGF[i].src_U_h=edg_height_UV;
		MT_DataGF[i].dst_Y_h=dst_height_Y;
		MT_DataGF[i].dst_U_h=dst_height_U;
		MT_DataGF[i].dst_V_h=dst_height_V;

		MT_DataGF[i].SubW_U=SubW_U;
		MT_DataGF[i].SubH_U=SubH_U;
	}

	uint8_t f_proc;
	const uint8_t offs_16b=(pixelsize==1) ? 0:8;

  if (chroma<5)
  {
	  f_proc=1+offs_16b;

	  for(uint8_t i=0; i<threads_number; i++)
		  MT_ThreadGF[i].f_process=f_proc;
	  if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);
  }

  switch (chroma)
  {
  case 0 :
	  if (pixelsize==1)
	  {
		  SetPlane(dst,PLANAR_U,0x80,vi);
		  SetPlane(dst,PLANAR_V,0x80,vi);
	  }
	  else
	  {
		  SetPlane_16(dst,PLANAR_U,0x80 << (bits_per_pixel-8),vi);
		  SetPlane_16(dst,PLANAR_V,0x80 << (bits_per_pixel-8),vi);
	  }
    break;
  case 1 :
  case 2 :
    break;
  case 3 :
  case 5 :
		  f_proc=2+offs_16b;

		  for(uint8_t i=0; i<threads_number; i++)
			  MT_ThreadGF[i].f_process=f_proc;
		  if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);
    break;
  case 4 :
  case 6 :
    if (!vi.Is444())
    {
	  if (!GuideChroma_Test(SubW_U,SubH_U)) env->ThrowError("aWarp4: Unsuported colorspace");

      if (edg->IsWritable())
	  {
		  f_proc=4+offs_16b;

		  for(uint8_t i=0; i<threads_number; i++)
			  MT_ThreadGF[i].f_process=f_proc;
		  if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);
	  }
      else
      {
        PVideoFrame tmp = env->NewVideoFrame(vi,64);

		unsigned char *dptmp_U = tmp->GetWritePtr(PLANAR_U);

		edg_pitch_U = tmp->GetPitch(PLANAR_U);
		pedg_U = tmp->GetReadPtr(PLANAR_U);
		
		f_proc=4+offs_16b;

		for(uint8_t i=0; i<threads_number; i++)
		{
			MT_ThreadGF[i].f_process=f_proc;

			MT_DataGF[i].dst_U1=dptmp_U;
			MT_DataGF[i].src_U2=(void *)pedg_U;
			MT_DataGF[i].src_pitch_U2=edg_pitch_U;
		}
		if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);
      }

	  f_proc=5+offs_16b;

	  for(uint8_t i=0; i<threads_number; i++)
		  MT_ThreadGF[i].f_process=f_proc;
	  if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);
    }
    else
    {
	  f_proc=7+offs_16b;

	  for(uint8_t i=0; i<threads_number; i++)
		  MT_ThreadGF[i].f_process=f_proc;
	  if (poolInterface->StartThreads(UserId,idxPool)) poolInterface->WaitThreadsEnd(UserId,idxPool);
    }
    break;
  default : break;
  }

	for(uint8_t i=0; i<threads_number; i++)
		MT_ThreadGF[i].f_process=0;

    poolInterface->ReleaseThreadPool(UserId,sleep,idxPool);
  }
  else
  {

  if (chroma<5)
  {
	  if (pixelsize==1)
		  Warp2_8(psrc_Y,pedg_Y,pdst_Y,src_pitch_Y,edg_pitch_Y,dst_pitch_Y,dst_row_size_Y,dst_height_Y,depth,depthV);
	  else
		  warp2_u16(psrc_Y,pedg_Y,pdst_Y,src_pitch_Y,edg_pitch_Y,dst_pitch_Y,dst_row_size_Y >> 1,dst_height_Y,
			depth,depthV,bits_per_pixel);
  }

  switch (chroma)
  {
  case 0 :
	  if (pixelsize==1)
	  {
		  SetPlane(dst,PLANAR_U,0x80,vi);
		  SetPlane(dst,PLANAR_V,0x80,vi);
	  }
	  else
	  {
		  SetPlane_16(dst,PLANAR_U,0x80 << (bits_per_pixel-8),vi);
		  SetPlane_16(dst,PLANAR_V,0x80 << (bits_per_pixel-8),vi);
	  }
    break;
  case 1 :
  case 2 :
    break;
  case 3 :
  case 5 :
	  if (pixelsize==1)
	  {
		  Warp2_8(psrc_U,pedg_U,pdst_U,src_pitch_U,edg_pitch_U,dst_pitch_U,dst_row_size_U,dst_height_U,depthC,depthVC);
		  Warp2_8(psrc_V,pedg_V,pdst_V,src_pitch_V,edg_pitch_V,dst_pitch_V,dst_row_size_V,dst_height_V,depthC,depthVC);
	  }
	  else
	  {
		  warp2_u16(psrc_U,pedg_U,pdst_U,src_pitch_U,edg_pitch_U,dst_pitch_U,dst_row_size_U >> 1,dst_height_U,
			  depthC,depthVC,bits_per_pixel);
		  warp2_u16(psrc_V,pedg_V,pdst_V,src_pitch_V,edg_pitch_V,dst_pitch_V,dst_row_size_V >> 1,dst_height_V,
			  depthC,depthVC,bits_per_pixel);
	  }
    break;
  case 4 :
  case 6 :
    if (!vi.Is444())
    {
      if (edg->IsWritable())
	  {
		  const bool TestC = (pixelsize==1) ? GuideChroma_8(pedg_Y,dpedg_U,edg_pitch_Y,edg_pitch_U,edg_height_UV,edg_width_UV,SubW_U,
			  SubH_U,cplace_mpeg2_flag):GuideChroma_16(pedg_Y,dpedg_U,edg_pitch_Y,edg_pitch_U,edg_height_UV,edg_width_UV >> 1,SubW_U,
			  SubH_U,cplace_mpeg2_flag);

		  if (!TestC) env->ThrowError("aWarp4: Unsuported colorspace");
	  }
      else
      {
        PVideoFrame tmp = env->NewVideoFrame(vi,64);

		const int32_t tmp_pitch_U = tmp->GetPitch(PLANAR_U);
		unsigned char *dptmp_U = tmp->GetWritePtr(PLANAR_U);
		const int32_t tmp_height_UV = tmp->GetHeight(PLANAR_U);
		const int32_t tmp_width_UV = tmp->GetRowSize(PLANAR_U);

		const bool TestC = (pixelsize==1) ? GuideChroma_8(pedg_Y,dptmp_U,edg_pitch_Y,tmp_pitch_U,tmp_height_UV,tmp_width_UV,SubW_U,
			SubH_U,cplace_mpeg2_flag):GuideChroma_16(pedg_Y,dptmp_U,edg_pitch_Y,tmp_pitch_U,tmp_height_UV,tmp_width_UV >> 1,SubW_U,
			SubH_U,cplace_mpeg2_flag);

		if (!TestC) env->ThrowError("aWarp4: Unsuported colorspace");

		pedg_U = tmp->GetReadPtr(PLANAR_U);
		edg_pitch_U = tmp_pitch_U;
      }
	  if (pixelsize==1)
	  {
		  Warp2_8(psrc_U,pedg_U,pdst_U,src_pitch_U,edg_pitch_U,dst_pitch_U,dst_row_size_U,dst_height_U,depthC,depthVC);
		  Warp2_8(psrc_V,pedg_U,pdst_V,src_pitch_V,edg_pitch_U,dst_pitch_V,dst_row_size_V,dst_height_V,depthC,depthVC);
	  }
	  else
	  {
		  warp2_u16(psrc_U,pedg_U,pdst_U,src_pitch_U,edg_pitch_U,dst_pitch_U,dst_row_size_U >> 1,dst_height_U,
			  depthC,depthVC,bits_per_pixel);
		  warp2_u16(psrc_V,pedg_U,pdst_V,src_pitch_V,edg_pitch_U,dst_pitch_V,dst_row_size_V >> 1,dst_height_V,
			  depthC,depthVC,bits_per_pixel);
	  }
    }
    else
    {
		 if (pixelsize==1)
		 {
			 Warp2_8(psrc_U,pedg_Y,pdst_U,src_pitch_U,edg_pitch_Y,dst_pitch_U,dst_row_size_U,dst_height_U,depthC,depthVC);
			 Warp2_8(psrc_V,pedg_Y,pdst_V,src_pitch_V,edg_pitch_Y,dst_pitch_V,dst_row_size_V,dst_height_V,depthC,depthVC);
		 }
		 else
		 {
			 warp2_u16(psrc_U,pedg_Y,pdst_U,src_pitch_U,edg_pitch_Y,dst_pitch_U,dst_row_size_U >> 1,dst_height_U,
				 depthC,depthVC,bits_per_pixel);
			 warp2_u16(psrc_V,pedg_Y,pdst_V,src_pitch_V,edg_pitch_Y,dst_pitch_V,dst_row_size_V >> 1,dst_height_V,
				 depthC,depthVC,bits_per_pixel);
		 }
    }
    break;
  default : break;
  }

  }

  return dst;
}


static bool is_cplace_mpeg2(const AVSValue &args, int pos)
{
  const char *cplace_0=args[pos].AsString("");
  const bool cplace_mpeg2_flag=(_stricmp(cplace_0, "MPEG2")==0);
  return (cplace_mpeg2_flag);
}


// Default number of blur passes by type: 0 radius 6 (2), 1 radius 2 (3), MarcFD's 2 HQ (6), 3 fast 3-pass (6), 4 fast 1-pass (2)
// (the same blur as aWarpSharp(blurlevel=2)). An invalid type is refused by the constructor.
static int DefaultBlurPasses(int type)
{
	static const int passes[5]={2,3,6,6,2};

	return((type>=0 && type<=4) ? passes[type]:2);
}


AVSValue __cdecl Create_aWarpSharp(AVSValue args, void *user_data, IScriptEnvironment *env)
{
	int threads,prefetch,thread_level;
	bool LogicalCores,MaxPhysCores,SetAffinity,sleep;

	uint8_t threads_number=1;

	if (!args[0].IsClip()) env->ThrowError("aWarpSharpMT: arg 0 must be a clip!");
	VideoInfo vi = args[0].AsClip()->GetVideoInfo();

	const bool avsp=env->FunctionExists("ConvertBits");

	int thresh,blur,blurt,depth,depthC,blurV,depthV,depthVC,blurC,blurVC,threshC;

	const ThreadLevelName TabLevel[8]={NoneThreadLevel,IdleThreadLevel,LowestThreadLevel,
		BelowThreadLevel,NormalThreadLevel,AboveThreadLevel,HighestThreadLevel,CriticalThreadLevel};

	bool negativePrefetch=false;

  switch ((int)(size_t)user_data)
  {
  case 0 :
	  {
	  if (!aWarpSharp_Enable_SSE2) env->ThrowError("aWarpSharp2: SSE2 capable CPU is required");

	  threads=args[14].AsInt(0);
	  LogicalCores=args[15].AsBool(true);
	  MaxPhysCores=args[16].AsBool(true);
	  SetAffinity=args[17].AsBool(false);
	  sleep = args[18].AsBool(false);
	  prefetch=args[19].AsInt(0);
	  thread_level=args[20].AsInt(6);

	  negativePrefetch=(prefetch<0)?true:false;
	  prefetch=abs(prefetch);

	  if ((threads<0) || (threads>MAX_MT_THREADS))
		  env->ThrowError("aWarpSharp2: [threads] must be between 0 and %ld.",MAX_MT_THREADS);
	  if (prefetch==0) prefetch=1;
	  if (prefetch>MAX_THREAD_POOL)
		  env->ThrowError("aWarpSharp2: [prefetch] can't be higher than %d.",MAX_THREAD_POOL);
	if ((thread_level<1) || (thread_level>7))
		env->ThrowError("aWarpSharp2: [ThreadLevel] must be between 1 and 7.");

	  if (threads!=1)
	  {
		  if (!poolInterface->CreatePool(prefetch)) env->ThrowError("aWarpSharp2: Unable to create ThreadPool!");

		  threads_number=poolInterface->GetThreadNumber(threads,LogicalCores);

		  if (threads_number==0) env->ThrowError("aWarpSharp2: Error with the TheadPool while getting CPU info!");

		  if (threads_number>1)
		  {
			  if (prefetch>1)
			  {
				  if (SetAffinity && (prefetch<=poolInterface->GetPhysicalCoreNumber()))
				  {
					  float delta=(float)poolInterface->GetPhysicalCoreNumber()/(float)prefetch,Offset=0.0f;

					  for(uint8_t i=0; i<prefetch; i++)
					  {
						  if (!poolInterface->AllocateThreads(threads_number,(uint8_t)ceil(Offset),0,
							  MaxPhysCores,true,true,TabLevel[thread_level],i))
						  {
							  poolInterface->DeAllocateAllThreads(true);
							  env->ThrowError("aWarpSharp2: Error with the TheadPool while allocating threadpool!");
						  }
						  Offset+=delta;
					  }
				  }
				  else
				  {
					  if (!poolInterface->AllocateThreads(threads_number,0,0,MaxPhysCores,false,true,TabLevel[thread_level],-1))
					  {
						  poolInterface->DeAllocateAllThreads(true);
						  env->ThrowError("aWarpSharp2: Error with the TheadPool while allocating threadpool!");
					  }
				  }
			  }
			  else
			  {
				  if (!poolInterface->AllocateThreads(threads_number,0,0,MaxPhysCores,SetAffinity,true,TabLevel[thread_level],-1))
				  {
					  poolInterface->DeAllocateAllThreads(true);
					  env->ThrowError("aWarpSharp2: Error with the TheadPool while allocating threadpool!");
				  }
			  }
		  }
	  }

	  thresh=args[1].AsInt(0x80);
	  blurt=args[3].AsInt(0);
	  args[2].Defined() ? blur=args[2].AsInt(-1) : blur=DefaultBlurPasses(blurt);
	  depth=args[4].AsInt(16);
	  args[6].Defined() ? depthC=args[6].AsInt(128) : depthC=(vi.Is444() ? depth:(depth>>1));
	  args[8].Defined() ? blurV=args[8].AsInt(-1) : blurV=blur;
	  args[9].Defined() ? depthV=args[9].AsInt(128) : depthV=depth;
	  args[10].Defined() ? depthVC=args[10].AsInt(128) : depthVC=depthC;
	  args[11].Defined() ? blurC=args[11].AsInt(-1) : blurC=(blur+1)>>1;
	  args[12].Defined() ? blurVC=args[12].AsInt(-1) : blurVC=blurC;
	  args[13].Defined() ? threshC=args[13].AsInt(-1) : threshC=thresh;

    return new aWarpSharp(args[0].AsClip(),thresh,blur,blurt,depth,args[5].AsInt(4),depthC,is_cplace_mpeg2(args,7),
		blurV,depthV,depthVC,blurC,blurVC,threshC,false,0,false,args[21].AsInt(0),args[22].AsInt(0),
		threads_number,sleep,negativePrefetch,avsp,env);
	break;
	  }
  case 1 :
	  {
	  if (!aWarpSharp_Enable_SSE2) env->ThrowError("aWarpSharp: SSE2 capable CPU is required");

	// "original" is the default, it's the aWarpSharp2 path with MarcFD's mask, blur and warp (aWarpSharp_ext)
	const bool original = args[7].AsBool(true);
	
	const double original_d = args[1].AsFloat(16.0);
	const double original_t = args[3].AsFloat(0.5);

    if (original)
	{
      if ((args[5].AsInt(2)<0) || (args[5].AsInt(2)>2))
        env->ThrowError("aWarpSharp(original=true): bm must be 0..2");
      if (!((original_d>=0.0) && (original_d<=64.0)))
        env->ThrowError("aWarpSharp(original=true): depth must be 0..64");
      if (!((original_t>=0.0) && (original_t<=1.0)))
        env->ThrowError("aWarpSharp(original=true): thresh must be 0..1");
      if ((args[2].AsInt(2)<1) || (args[2].AsInt(2)>4))
        env->ThrowError("aWarpSharp(original=true): blurlevel must be 1..4");
      if ((args[4].AsInt(1)<0) || (args[4].AsInt(1)>2))
        env->ThrowError("aWarpSharp(original=true): cm must be 0..2");
    }

    const int original_depth = (original) ? int(original_d*args[2].AsInt(2)*128.0) : 0; // 0..32768, the engine limits it to 32767
	blurt = (args[5].AsInt(2)!=2)?1:0;
    const int blurlevel = args[2].AsInt(2);
    const unsigned int cm = args[4].AsInt(1);
    static const char map[4] = {1,4,3,2};


	  threads=args[8].AsInt(0);
	  LogicalCores=args[9].AsBool(true);
	  MaxPhysCores=args[10].AsBool(true);
	  SetAffinity=args[11].AsBool(false);
	  sleep = args[12].AsBool(false);
	  prefetch=args[13].AsInt(0);
	  thread_level=args[14].AsInt(6);

	  negativePrefetch=(prefetch<0)?true:false;
	  prefetch=abs(prefetch);

	  if ((threads<0) || (threads>MAX_MT_THREADS))
		  env->ThrowError("aWarpSharp: [threads] must be between 0 and %ld.",MAX_MT_THREADS);
	  if (prefetch==0) prefetch=1;
	  if (prefetch>MAX_THREAD_POOL)
		  env->ThrowError("aWarpSharp: [prefetch] can't be higher than %d.",MAX_THREAD_POOL);
	if ((thread_level<1) || (thread_level>7))
		env->ThrowError("aWarpSharp: [ThreadLevel] must be between 1 and 7.");

	  if (threads!=1)
	  {
		  if (!poolInterface->CreatePool(prefetch)) env->ThrowError("aWarpSharp: Unable to create ThreadPool!");

		  threads_number=poolInterface->GetThreadNumber(threads,LogicalCores);

		  if (threads_number==0) env->ThrowError("aWarpSharp: Error with the TheadPool while getting CPU info!");

		  if (threads_number>1)
		  {
			  if (prefetch>1)
			  {
				  if (SetAffinity && (prefetch<=poolInterface->GetPhysicalCoreNumber()))
				  {
					  float delta=(float)poolInterface->GetPhysicalCoreNumber()/(float)prefetch,Offset=0.0f;

					  for(uint8_t i=0; i<prefetch; i++)
					  {
						  if (!poolInterface->AllocateThreads(threads_number,(uint8_t)ceil(Offset),0,
							  MaxPhysCores,true,true,TabLevel[thread_level],i))
						  {
							  poolInterface->DeAllocateAllThreads(true);
							  env->ThrowError("aWarpSharp: Error with the TheadPool while allocating threadpool!");
						  }
						  Offset+=delta;
					  }
				  }
				  else
				  {
					  if (!poolInterface->AllocateThreads(threads_number,0,0,MaxPhysCores,false,true,TabLevel[thread_level],-1))
					  {
						  poolInterface->DeAllocateAllThreads(true);
						  env->ThrowError("aWarpSharp: Error with the TheadPool while allocating threadpool!");
					  }
				  }
			  }
			  else
			  {
				  if (!poolInterface->AllocateThreads(threads_number,0,0,MaxPhysCores,SetAffinity,true,TabLevel[thread_level],-1))
				  {
					  poolInterface->DeAllocateAllThreads(true);
					  env->ThrowError("aWarpSharp: Error with the TheadPool while allocating threadpool!");
				  }
			  }
		  }
	  }

	  thresh=int(args[3].AsFloat(0.5)*256.0);
	  int chroma_v,mask_v=0,wmode_v=0;

	  if (original)
	  {
		  // aWarpSharp2 with MarcFD's mask (mask=1), blur (type 2..4 for bm 0..2) and warp (wmode=1).
		  // bm 0 and 1 run three passes per blur level, the warp takes original_depth (finer than depth) directly.
		  static const int types[3]={2,3,4},chromas[3]={2,4,3};
		  const int bm=args[5].AsInt(2);
		  const int k=(bm==2) ? 1:3;

		  thresh &= 255; // beta 1 passes the threshold as a byte
		  blurt=types[bm];
		  blur=blurlevel*k;
		  blurC=(blurlevel/2)*k;
		  depth=depthC=0; // not used, the depth is original_depth
		  chroma_v=chromas[cm];
		  mask_v=1;
		  wmode_v=1;
	  }
	  else
	  {
		  blur=(blurt==1)?(blurlevel*3):blurlevel;
		  depth=int(args[1].AsFloat(16.0)*blurlevel*0.5);
		  depthC=vi.Is444() ? depth:(depth>>1);
		  blurC=(blur+1)>>1;
		  chroma_v=(cm<4)?map[cm]:-1;
	  }
	  blurV=blur;
	  depthV=depth;
	  depthVC=depthC;
	  blurVC=blurC;
	  threshC=thresh;

    return new aWarpSharp(args[0].AsClip(),thresh,blur,blurt,depth,chroma_v,depthC,false,
		blurV,depthV,depthVC,blurC,blurVC,threshC,original,original_depth,args[6].AsBool(false),
		mask_v,wmode_v,threads_number,sleep,negativePrefetch,avsp,env);
	break;
	  }
  case 2 :
	  {

	  threads=args[4].AsInt(0);
	  LogicalCores=args[5].AsBool(true);
	  MaxPhysCores=args[6].AsBool(true);
	  SetAffinity=args[7].AsBool(false);
	  sleep = args[8].AsBool(false);
	  prefetch=args[9].AsInt(0);
	  thread_level=args[10].AsInt(6);

	  if (!aWarpSharp_Enable_SSE2) env->ThrowError("aSobel: SSE2 capable CPU is required");

	  negativePrefetch=(prefetch<0)?true:false;
	  prefetch=abs(prefetch);

	  if ((threads<0) || (threads>MAX_MT_THREADS))
		  env->ThrowError("aSobel: [threads] must be between 0 and %ld.",MAX_MT_THREADS);
	  if (prefetch==0) prefetch=1;
	  if (prefetch>MAX_THREAD_POOL)
		  env->ThrowError("aSobel: [prefetch] can't be higher than %d.",MAX_THREAD_POOL);
	if ((thread_level<1) || (thread_level>7))
		env->ThrowError("aSobel: [ThreadLevel] must be between 1 and 7.");

	  if (threads!=1)
	  {
		  if (!poolInterface->CreatePool(prefetch)) env->ThrowError("aSobel: Unable to create ThreadPool!");

		  threads_number=poolInterface->GetThreadNumber(threads,LogicalCores);

		  if (threads_number==0) env->ThrowError("aSobel: Error with the TheadPool while getting CPU info!");

		  if (threads_number>1)
		  {
			  if (prefetch>1)
			  {
				  if (SetAffinity && (prefetch<=poolInterface->GetPhysicalCoreNumber()))
				  {
					  float delta=(float)poolInterface->GetPhysicalCoreNumber()/(float)prefetch,Offset=0.0f;

					  for(uint8_t i=0; i<prefetch; i++)
					  {
						  if (!poolInterface->AllocateThreads(threads_number,(uint8_t)ceil(Offset),0,
							  MaxPhysCores,true,true,TabLevel[thread_level],i))
						  {
							  poolInterface->DeAllocateAllThreads(true);
							  env->ThrowError("aSobel: Error with the TheadPool while allocating threadpool!");
						  }
						  Offset+=delta;
					  }
				  }
				  else
				  {
					  if (!poolInterface->AllocateThreads(threads_number,0,0,MaxPhysCores,false,true,TabLevel[thread_level],-1))
					  {
						  poolInterface->DeAllocateAllThreads(true);
						  env->ThrowError("aSobel: Error with the TheadPool while allocating threadpool!");
					  }
				  }
			  }
			  else
			  {
				  if (!poolInterface->AllocateThreads(threads_number,0,0,MaxPhysCores,SetAffinity,true,TabLevel[thread_level],-1))
				  {
					  poolInterface->DeAllocateAllThreads(true);
					  env->ThrowError("aSobel: Error with the TheadPool while allocating threadpool!");
				  }
			  }
		  }
	  }

	  thresh=args[1].AsInt(0x80);
	  args[3].Defined() ? threshC=args[3].AsInt(-1) : threshC=thresh;

	return new aSobel(args[0].AsClip(),thresh,args[2].AsInt(1),threshC,args[11].AsInt(0),threads_number,sleep,negativePrefetch,avsp,env);
	break;
	  }
  case 3 :
	  {

	  threads=args[7].AsInt(0);
	  LogicalCores=args[8].AsBool(true);
	  MaxPhysCores=args[9].AsBool(true);
	  SetAffinity=args[10].AsBool(false);
	  sleep = args[11].AsBool(false);
	  prefetch=args[12].AsInt(0);
	  thread_level=args[13].AsInt(6);

	  if (!aWarpSharp_Enable_SSE2) env->ThrowError("aBlur: SSE2 capable CPU is required");

	  negativePrefetch=(prefetch<0)?true:false;
	  prefetch=abs(prefetch);

	  if ((threads<0) || (threads>MAX_MT_THREADS))
		  env->ThrowError("aBlur: [threads] must be between 0 and %ld.",MAX_MT_THREADS);
	  if (prefetch==0) prefetch=1;
	  if (prefetch>MAX_THREAD_POOL)
		  env->ThrowError("aBlur: [prefetch] can't be higher than %d.",MAX_THREAD_POOL);
	if ((thread_level<1) || (thread_level>7))
		env->ThrowError("aBlur: [ThreadLevel] must be between 1 and 7.");

	  if (threads!=1)
	  {
		  if (!poolInterface->CreatePool(prefetch)) env->ThrowError("aBlur: Unable to create ThreadPool!");

		  threads_number=poolInterface->GetThreadNumber(threads,LogicalCores);

		  if (threads_number==0) env->ThrowError("aBlur: Error with the TheadPool while getting CPU info!");

		  if (threads_number>1)
		  {
			  if (prefetch>1)
			  {
				  if (SetAffinity && (prefetch<=poolInterface->GetPhysicalCoreNumber()))
				  {
					  float delta=(float)poolInterface->GetPhysicalCoreNumber()/(float)prefetch,Offset=0.0f;

					  for(uint8_t i=0; i<prefetch; i++)
					  {
						  if (!poolInterface->AllocateThreads(threads_number,(uint8_t)ceil(Offset),0,
							  MaxPhysCores,true,true,TabLevel[thread_level],i))
						  {
							  poolInterface->DeAllocateAllThreads(true);
							  env->ThrowError("aBlur: Error with the TheadPool while allocating threadpool!");
						  }
						  Offset+=delta;
					  }
				  }
				  else
				  {
					  if (!poolInterface->AllocateThreads(threads_number,0,0,MaxPhysCores,false,true,TabLevel[thread_level],-1))
					  {
						  poolInterface->DeAllocateAllThreads(true);
						  env->ThrowError("aBlur: Error with the TheadPool while allocating threadpool!");
					  }
				  }
			  }
			  else
			  {
				  if (!poolInterface->AllocateThreads(threads_number,0,0,MaxPhysCores,SetAffinity,true,TabLevel[thread_level],-1))
				  {
					  poolInterface->DeAllocateAllThreads(true);
					  env->ThrowError("aBlur: Error with the TheadPool while allocating threadpool!");
				  }
			  }
		  }
	  }

	  blurt=args[2].AsInt(1);
	  args[1].Defined() ? blur=args[1].AsInt(-1) : blur=DefaultBlurPasses(blurt);
	  args[4].Defined() ? blurV=args[4].AsInt(-1) : blurV=blur;
	  args[5].Defined() ? blurC=args[5].AsInt(-1) : blurC=(blur+1)>>1;
	  args[6].Defined() ? blurVC=args[6].AsInt(-1) : blurVC=blurC;

    return new aBlur(args[0].AsClip(),blur,blurt,args[3].AsInt(1),blurV,blurC,blurVC,threads_number,sleep,negativePrefetch,avsp,env);
	break;
	  }
  case 4 :
	  {

	  threads=args[8].AsInt(0);
	  LogicalCores=args[9].AsBool(true);
	  MaxPhysCores=args[10].AsBool(true);
	  SetAffinity=args[11].AsBool(false);
	  sleep = args[12].AsBool(false);
	  prefetch=args[13].AsInt(0);
	  thread_level=args[14].AsInt(6);

	  if (!aWarpSharp_Enable_SSE2) env->ThrowError("aWarp: SSE2 capable CPU is required");

	  negativePrefetch=(prefetch<0)?true:false;
	  prefetch=abs(prefetch);

	  if ((threads<0) || (threads>MAX_MT_THREADS))
		  env->ThrowError("aWarp: [threads] must be between 0 and %ld.",MAX_MT_THREADS);
	  if (prefetch==0) prefetch=1;
	  if (prefetch>MAX_THREAD_POOL)
		  env->ThrowError("aWarp: [prefetch] can't be higher than %d.",MAX_THREAD_POOL);
	if ((thread_level<1) || (thread_level>7))
		env->ThrowError("aWarp: [ThreadLevel] must be between 1 and 7.");

	  if (threads!=1)
	  {
		  if (!poolInterface->CreatePool(prefetch)) env->ThrowError("aWarp: Unable to create ThreadPool!");

		  threads_number=poolInterface->GetThreadNumber(threads,LogicalCores);

		  if (threads_number==0) env->ThrowError("aWarp: Error with the TheadPool while getting CPU info!");

		  if (threads_number>1)
		  {
			  if (prefetch>1)
			  {
				  if (SetAffinity && (prefetch<=poolInterface->GetPhysicalCoreNumber()))
				  {
					  float delta=(float)poolInterface->GetPhysicalCoreNumber()/(float)prefetch,Offset=0.0f;

					  for(uint8_t i=0; i<prefetch; i++)
					  {
						  if (!poolInterface->AllocateThreads(threads_number,(uint8_t)ceil(Offset),0,
							  MaxPhysCores,true,true,TabLevel[thread_level],i))
						  {
							  poolInterface->DeAllocateAllThreads(true);
							  env->ThrowError("aWarp: Error with the TheadPool while allocating threadpool!");
						  }
						  Offset+=delta;
					  }
				  }
				  else
				  {
					  if (!poolInterface->AllocateThreads(threads_number,0,0,MaxPhysCores,false,true,TabLevel[thread_level],-1))
					  {
						  poolInterface->DeAllocateAllThreads(true);
						  env->ThrowError("aWarp: Error with the TheadPool while allocating threadpool!");
					  }
				  }
			  }
			  else
			  {
				  if (!poolInterface->AllocateThreads(threads_number,0,0,MaxPhysCores,SetAffinity,true,TabLevel[thread_level],-1))
				  {
					  poolInterface->DeAllocateAllThreads(true);
					  env->ThrowError("aWarp: Error with the TheadPool while allocating threadpool!");
				  }
			  }
		  }
	  }

	  depth=args[2].AsInt(3);
	  args[4].Defined() ? depthC=args[4].AsInt(128) : depthC=(vi.Is444() ? depth:(depth>>1));
	  args[6].Defined() ? depthV=args[6].AsInt(128) : depthV=depth;
	  args[7].Defined() ? depthVC=args[7].AsInt(128) : depthVC=depthC;

    return new aWarp(args[0].AsClip(),args[1].AsClip(),depth,args[3].AsInt(4),depthC,is_cplace_mpeg2(args,5),
		depthV,depthVC,args[15].AsInt(0),threads_number,sleep,negativePrefetch,avsp,env);
	break;
	  }
  case 5 :
	  {
	  threads=args[8].AsInt(0);
	  LogicalCores=args[9].AsBool(true);
	  MaxPhysCores=args[10].AsBool(true);
	  SetAffinity=args[11].AsBool(false);
	  sleep = args[12].AsBool(false);
	  prefetch=args[13].AsInt(0);
	  thread_level=args[14].AsInt(6);

	  if (!aWarpSharp_Enable_SSE2) env->ThrowError("aWarp4: SSE2 capable CPU is required");

	  negativePrefetch=(prefetch<0)?true:false;
	  prefetch=abs(prefetch);

	  if ((threads<0) || (threads>MAX_MT_THREADS))
		  env->ThrowError("aWarp4: [threads] must be between 0 and %ld.",MAX_MT_THREADS);
	  if (prefetch==0) prefetch=1;
	  if (prefetch>MAX_THREAD_POOL)
		  env->ThrowError("aWarp4: [prefetch] can't be higher than %d.",MAX_THREAD_POOL);
	if ((thread_level<1) || (thread_level>7))
		env->ThrowError("aWarp4: [ThreadLevel] must be between 1 and 7.");

	  if (threads!=1)
	  {
		  if (!poolInterface->CreatePool(prefetch)) env->ThrowError("aWarp4: Unable to create ThreadPool!");

		  threads_number=poolInterface->GetThreadNumber(threads,LogicalCores);

		  if (threads_number==0) env->ThrowError("aWarp4: Error with the TheadPool while getting CPU info!");

		  if (threads_number>1)
		  {
			  if (prefetch>1)
			  {
				  if (SetAffinity && (prefetch<=poolInterface->GetPhysicalCoreNumber()))
				  {
					  float delta=(float)poolInterface->GetPhysicalCoreNumber()/(float)prefetch,Offset=0.0f;

					  for(uint8_t i=0; i<prefetch; i++)
					  {
						  if (!poolInterface->AllocateThreads(threads_number,(uint8_t)ceil(Offset),0,
							  MaxPhysCores,true,true,TabLevel[thread_level],i))
						  {
							  poolInterface->DeAllocateAllThreads(true);
							  env->ThrowError("aWarp4: Error with the TheadPool while allocating threadpool!");
						  }
						  Offset+=delta;
					  }
				  }
				  else
				  {
					  if (!poolInterface->AllocateThreads(threads_number,0,0,MaxPhysCores,false,true,TabLevel[thread_level],-1))
					  {
						  poolInterface->DeAllocateAllThreads(true);
						  env->ThrowError("aWarp4: Error with the TheadPool while allocating threadpool!");
					  }
				  }
			  }
			  else
			  {
				  if (!poolInterface->AllocateThreads(threads_number,0,0,MaxPhysCores,SetAffinity,true,TabLevel[thread_level],-1))
				  {
					  poolInterface->DeAllocateAllThreads(true);
					  env->ThrowError("aWarp4: Error with the TheadPool while allocating threadpool!");
				  }
			  }
		  }
	  }

	  depth=args[2].AsInt(3);
	  args[4].Defined() ? depthC=args[4].AsInt(128) : depthC=(vi.Is444() ? depth:(depth>>1));
	  args[6].Defined() ? depthV=args[6].AsInt(128) : depthV=depth;
	  args[7].Defined() ? depthVC=args[7].AsInt(128) : depthVC=depthC;

    return new aWarp4(args[0].AsClip(),args[1].AsClip(),depth,args[3].AsInt(4),depthC,is_cplace_mpeg2(args,5),
		depthV,depthVC,threads_number,sleep,negativePrefetch,avsp,env);
	break;
	  }
  default : break;
  }
  return NULL;
}

// thresh: 0..255
// blur:   0..?
// type:   0..1
// depth:  -128..127
// chroma modes:
// 0 - zero
// 1 - don't care
// 2 - copy
// 3 - process
// 4 - guide by luma - warp only
// remap from MarcFD's aWarpSharp: thresh=_thresh*256, blur=_blurlevel, type= (bm=0)->1, (bm=2)->0, depth=_depth*_blurlevel/2, chroma= 0->2, 1->4, 2->3

/* New 2.6 requirement!!! */
// Declare and initialise server pointers static storage.
const AVS_Linkage *AVS_linkage = 0;

/* New 2.6 requirement!!! */
// DLL entry point called from LoadPlugin() to setup a user plugin.
extern "C" __declspec(dllexport) const char* __stdcall
AvisynthPluginInit3(IScriptEnvironment* env, const AVS_Linkage* const vectors)
{

  /* New 2.6 requirment!!! */
  // Save the server pointers.
  AVS_linkage = vectors;

  poolInterface=ThreadPoolInterface::Init(0);

  aWarpSharp_Enable_SSE2=(env->GetCPUFlags() & CPUF_SSE2)!=0;
  aWarpSharp_Enable_SSE41=(env->GetCPUFlags() & CPUF_SSE4_1)!=0;
  aWarpSharp_Enable_AVX=(env->GetCPUFlags() & CPUF_AVX)!=0;

  env->AddFunction("aWarpSharp2", "c[thresh]i[blur]i[type]i[depth]i[chroma]i[depthC]i[cplace]s[blurV]i[depthV]i[depthVC]i" \
	  "[blurC]i[blurVC]i[threshC]i[threads]i[logicalCores]b[MaxPhysCore]b[SetAffinity]b[sleep]b[prefetch]i[ThreadLevel]i[mask]i[wmode]i", Create_aWarpSharp, (void*)0);
  env->AddFunction("aWarpSharp", "c[depth]f[blurlevel]i[thresh]f[cm]i[bm]i[show]b[original]b" \
	  "[threads]i[logicalCores]b[MaxPhysCore]b[SetAffinity]b[sleep]b[prefetch]i[ThreadLevel]i", Create_aWarpSharp, (void*)1);
  env->AddFunction("aSobel", "c[thresh]i[chroma]i[threshC]i" \
	  "[threads]i[logicalCores]b[MaxPhysCore]b[SetAffinity]b[sleep]b[prefetch]i[ThreadLevel]i[mask]i", Create_aWarpSharp, (void*)2);
  env->AddFunction("aBlur", "c[blur]i[type]i[chroma]i[blurV]i[blurC]i[blurVC]i" \
	  "[threads]i[logicalCores]b[MaxPhysCore]b[SetAffinity]b[sleep]b[prefetch]i[ThreadLevel]i", Create_aWarpSharp, (void*)3);
  env->AddFunction("aWarp", "cc[depth]i[chroma]i[depthC]i[cplace]s[depthV]i[depthVC]i" \
	  "[threads]i[logicalCores]b[MaxPhysCore]b[SetAffinity]b[sleep]b[prefetch]i[ThreadLevel]i[wmode]i", Create_aWarpSharp, (void*)4);
  env->AddFunction("aWarp4", "cc[depth]i[chroma]i[depthC]i[cplace]s[depthV]i[depthVC]i" \
	  "[threads]i[logicalCores]b[MaxPhysCore]b[SetAffinity]b[sleep]b[prefetch]i[ThreadLevel]i", Create_aWarpSharp, (void*)5);

  return AWARPSHARP_VERSION;
}
