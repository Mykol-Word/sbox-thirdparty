// ati_compress_wrapper replacement backed by Flint's BC1 to BC5 encoders. Exports the two entry points the engine
// resolves, taking the ATI_TC structures as the engine lays them out:
//
//   ATI_TC_DWORD ATI_TC_CalculateBufferSize_Wrapper( const ATI_TC_Texture *texture )
//   ATI_TC_ERROR ATI_TC_ConvertTexture_Wrapper( const ATI_TC_Texture *source, ATI_TC_Texture *destination,
//       const ATI_TC_CompressOptions *options, ATI_TC_Feedback_Proc feedback, DWORD_PTR user1, DWORD_PTR user2 )
//
// Converts ARGB_8888 to DXT1, DXT3, DXT5, ATI1N, ATI2N or BC1 to BC5, and back. BC4 encodes red, BC5 red and green,
// as the ATI codec does. Large images are encoded on the GPU when there is one, to the same bytes.
#include "flint_bcn.h"
#include "flint_gpu.h"
#include <algorithm>
#include <atomic>
#include <functional>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <thread>
#include <vector>

#if defined( _WIN32 )
	#define ATI_EXPORT extern "C" __declspec( dllexport )
#else
	#define ATI_EXPORT extern "C" __attribute__( ( visibility( "default" ) ) )
#endif

struct AtiTexture
{
	uint32_t dwSize;
	uint32_t dwWidth;
	uint32_t dwHeight;
	uint32_t dwPitch;
	uint32_t format;
	uint32_t dwDataSize;
	uint8_t *pData;
};

// ATI_TC_CompressOptions, up to the last field the engine sets
struct AtiCompressOptions
{
	uint32_t dwSize;
	uint32_t bUseChannelWeighting;
	double fWeightingRed;
	double fWeightingGreen;
	double fWeightingBlue;
	uint32_t bUseAdaptiveWeighting;
	uint32_t bDXT1UseAlpha;
	uint32_t nAlphaThreshold;
	uint32_t bDisableMultiThreading;
	uint32_t nCompressionSpeed; // 0 normal, 1 fast, 2 superfast
};

static_assert( sizeof( AtiTexture ) == 32, "ATI_TC_Texture layout changed" );
static_assert( offsetof( AtiCompressOptions, fWeightingRed ) == 8, "ATI_TC_CompressOptions weights moved" );
static_assert( offsetof( AtiCompressOptions, bUseAdaptiveWeighting ) == 32, "ATI_TC_CompressOptions flags moved" );
static_assert( offsetof( AtiCompressOptions, nCompressionSpeed ) == 48, "ATI_TC_CompressOptions speed moved" );

enum Format : uint32_t
{
	ARGB_8888 = 1,
	RGB_888 = 2,
	DXT1 = 15,
	DXT3 = 16,
	DXT5 = 17,
	ATI1N = 24,
	ATI2N = 25,
	BC1 = 28,
	BC2 = 29,
	BC3 = 30,
	BC4 = 31,
	BC5 = 32,
};

enum Error : uint32_t
{
	OK = 0,
	ErrInvalidSource = 2,
	ErrInvalidDest = 3,
	ErrUnsupportedSource = 4,
	ErrUnsupportedDest = 5,
	ErrSizeMismatch = 6,
};

// Bytes per 4x4 block of a compressed format, or 0 for anything else
static uint32_t BlockBytes( uint32_t format )
{
	switch ( format )
	{
	case DXT1:
	case BC1:
	case ATI1N:
	case BC4:
		return 8;

	case DXT3:
	case DXT5:
	case BC2:
	case BC3:
	case ATI2N:
	case BC5:
		return 16;

	default:
		return 0;
	}
}

static void EncodeBlock( uint32_t format, const uint8_t rgba[64], uint8_t *out, const flint::BcnOptions &options )
{
	switch ( format )
	{
	case DXT1:
	case BC1: flint::EncodeBC1( rgba, out, options ); break;
	case DXT3:
	case BC2: flint::EncodeBC2( rgba, out, options ); break;
	case DXT5:
	case BC3: flint::EncodeBC3( rgba, out, options ); break;
	case ATI1N:
	case BC4: flint::EncodeBC4( rgba, 4, out, options ); break;
	case ATI2N:
	case BC5: flint::EncodeBC5( rgba, out, options ); break;
	}
}

static void DecodeBlock( uint32_t format, const uint8_t *block, uint8_t rgba[16][4] )
{
	switch ( format )
	{
	case DXT1:
	case BC1: flint::DecodeBC1( block, rgba ); break;
	case DXT3:
	case BC2: flint::DecodeBC2( block, rgba ); break;
	case DXT5:
	case BC3: flint::DecodeBC3( block, rgba ); break;
	case ATI1N:
	case BC4: flint::DecodeBC4( block, rgba ); break;
	case ATI2N:
	case BC5: flint::DecodeBC5( block, rgba ); break;
	}
}

static flint::BcnOptions ReadOptions( const AtiCompressOptions *options, bool &threaded )
{
	flint::BcnOptions bcnOptions;
	threaded = true;
	if ( !options || options->dwSize < offsetof( AtiCompressOptions, nCompressionSpeed ) + sizeof( uint32_t ) ) return bcnOptions;

	if ( options->bUseChannelWeighting )
	{
		const double weights[3] = { options->fWeightingRed, options->fWeightingGreen, options->fWeightingBlue };
		for ( int c = 0; c < 3; c++ )
		{
			const bool usable = weights[c] > 0 && weights[c] < 1e6;
			bcnOptions.weights[c] = usable ? (uint32_t)lround( weights[c] * 10000.0 ) : 0;
		}
		bcnOptions.adaptive = options->bUseAdaptiveWeighting != 0;
	}

	bcnOptions.effort = options->nCompressionSpeed == 0 ? 1 : 0;
	threaded = options->bDisableMultiThreading == 0;
	return bcnOptions;
}

// Runs work( row ) for every block row, on up to 16 threads unless threading is off or the image is small
static void ForEachRow( uint32_t rowCount, bool threaded, const std::function<void( uint32_t )> &work )
{
	const unsigned threadCount = threaded ? std::min( std::thread::hardware_concurrency(), 16u ) : 1;
	if ( threadCount <= 1 || rowCount < 64 )
	{
		for ( uint32_t row = 0; row < rowCount; row++ ) work( row );
		return;
	}

	std::atomic<uint32_t> nextRow{ 0 };
	std::vector<std::thread> threads;
	for ( unsigned t = 0; t < threadCount; t++ )
	{
		threads.emplace_back( [&] {
			for ( uint32_t row = nextRow++; row < rowCount; row = nextRow++ ) work( row );
		} );
	}
	for ( std::thread &thread : threads ) thread.join();
}

// Reads a 4x4 block of B, G, R, A pixels as R, G, B, A, repeating the last column and row past the image's edges
static void GatherBlock( const AtiTexture &source, uint32_t blockX, uint32_t blockY, uint8_t rgba[64] )
{
	const uint32_t pitch = source.dwPitch ? source.dwPitch : source.dwWidth * 4;
	for ( uint32_t y = 0; y < 4; y++ )
	{
		const uint32_t sourceY = std::min( blockY * 4 + y, source.dwHeight - 1 );
		for ( uint32_t x = 0; x < 4; x++ )
		{
			const uint32_t sourceX = std::min( blockX * 4 + x, source.dwWidth - 1 );
			const uint8_t *bgra = source.pData + (size_t)sourceY * pitch + sourceX * 4;
			uint8_t *pixel = &rgba[( y * 4 + x ) * 4];
			pixel[0] = bgra[2];
			pixel[1] = bgra[1];
			pixel[2] = bgra[0];
			pixel[3] = bgra[3];
		}
	}
}

// Writes a decoded block as B, G, R, A pixels, skipping those past the image's edges
static void ScatterBlock( const uint8_t rgba[16][4], uint32_t blockX, uint32_t blockY, uint32_t width, uint32_t height, const AtiTexture &destination )
{
	const uint32_t pitch = destination.dwPitch ? destination.dwPitch : width * 4;
	for ( uint32_t y = 0; y < 4; y++ )
	{
		for ( uint32_t x = 0; x < 4; x++ )
		{
			const uint32_t pixelX = blockX * 4 + x, pixelY = blockY * 4 + y;
			if ( pixelX >= width || pixelY >= height ) continue;

			uint8_t *bgra = destination.pData + (size_t)pixelY * pitch + pixelX * 4;
			const uint8_t *pixel = rgba[y * 4 + x];
			bgra[0] = pixel[2];
			bgra[1] = pixel[1];
			bgra[2] = pixel[0];
			bgra[3] = pixel[3];
		}
	}
}

// Images this big or bigger go to the GPU when there is one; for smaller ones the round trip costs more than it saves
static const uint64_t kGpuMinPixels = 256 * 256;

// The GPU path's name for a destination format. False for formats it doesn't write.
static bool GpuFormat( uint32_t format, flint::BcnFormat &gpuFormat )
{
	switch ( format )
	{
	case DXT1:
	case BC1: gpuFormat = flint::BcnFormat::BC1; return true;
	case DXT3:
	case BC2: gpuFormat = flint::BcnFormat::BC2; return true;
	case DXT5:
	case BC3: gpuFormat = flint::BcnFormat::BC3; return true;
	case ATI1N:
	case BC4: gpuFormat = flint::BcnFormat::BC4; return true;
	case ATI2N:
	case BC5: gpuFormat = flint::BcnFormat::BC5; return true;
	default: return false;
	}
}

static uint32_t Compress( const AtiTexture &source, const AtiTexture &destination, const flint::BcnOptions &options, bool threaded )
{
	const uint32_t blockBytes = BlockBytes( destination.format );
	if ( !blockBytes ) return ErrUnsupportedDest;
	if ( destination.dwWidth != source.dwWidth || destination.dwHeight != source.dwHeight ) return ErrSizeMismatch;

	const uint32_t blocksWide = ( source.dwWidth + 3 ) / 4;
	const uint32_t blocksHigh = ( source.dwHeight + 3 ) / 4;
	if ( destination.dwDataSize && destination.dwDataSize < blocksWide * blocksHigh * blockBytes ) return ErrInvalidDest;

	const uint32_t pitch = source.dwPitch ? source.dwPitch : source.dwWidth * 4;
	flint::BcnFormat gpuFormat;
	if ( (uint64_t)source.dwWidth * source.dwHeight >= kGpuMinPixels && GpuFormat( destination.format, gpuFormat ) &&
		flint::GpuBcnEncodeImage( gpuFormat, source.pData, source.dwWidth, source.dwHeight, pitch, destination.pData, options ) )
	{
		return OK;
	}

	ForEachRow( blocksHigh, threaded, [&]( uint32_t blockY ) {
		for ( uint32_t blockX = 0; blockX < blocksWide; blockX++ )
		{
			uint8_t rgba[64];
			GatherBlock( source, blockX, blockY, rgba );
			EncodeBlock( destination.format, rgba, destination.pData + ( (size_t)blockY * blocksWide + blockX ) * blockBytes, options );
		}
	} );
	return OK;
}

static uint32_t Decompress( const AtiTexture &source, const AtiTexture &destination )
{
	const uint32_t blockBytes = BlockBytes( source.format );
	const uint32_t blocksWide = ( source.dwWidth + 3 ) / 4;
	const uint32_t blocksHigh = ( source.dwHeight + 3 ) / 4;
	for ( uint32_t blockY = 0; blockY < blocksHigh; blockY++ )
	{
		for ( uint32_t blockX = 0; blockX < blocksWide; blockX++ )
		{
			uint8_t rgba[16][4];
			DecodeBlock( source.format, source.pData + ( (size_t)blockY * blocksWide + blockX ) * blockBytes, rgba );
			ScatterBlock( rgba, blockX, blockY, source.dwWidth, source.dwHeight, destination );
		}
	}
	return OK;
}

ATI_EXPORT uint32_t ATI_TC_CalculateBufferSize_Wrapper( const AtiTexture *texture )
{
	if ( !texture || texture->dwWidth == 0 || texture->dwHeight == 0 ) return 0;

	const uint32_t blockBytes = BlockBytes( texture->format );
	if ( blockBytes ) return ( ( texture->dwWidth + 3 ) / 4 ) * ( ( texture->dwHeight + 3 ) / 4 ) * blockBytes;

	const uint32_t bytesPerPixel = texture->format == RGB_888 ? 3 : 4;
	const uint32_t pitch = texture->dwPitch ? texture->dwPitch : texture->dwWidth * bytesPerPixel;
	return pitch * texture->dwHeight;
}

ATI_EXPORT uint32_t ATI_TC_ConvertTexture_Wrapper( const AtiTexture *source, AtiTexture *destination, const AtiCompressOptions *options,
	void * /* feedback */, uintptr_t /* user1 */, uintptr_t /* user2 */ )
{
	if ( !source || !source->pData || source->dwWidth == 0 || source->dwHeight == 0 ) return ErrInvalidSource;
	if ( !destination || !destination->pData ) return ErrInvalidDest;
	flint::BcnInit();

	if ( source->format == ARGB_8888 )
	{
		bool threaded;
		const flint::BcnOptions bcnOptions = ReadOptions( options, threaded );
		return Compress( *source, *destination, bcnOptions, threaded );
	}

	if ( destination->format == ARGB_8888 && BlockBytes( source->format ) ) return Decompress( *source, *destination );

	return BlockBytes( destination->format ) ? ErrUnsupportedSource : ErrUnsupportedDest;
}
