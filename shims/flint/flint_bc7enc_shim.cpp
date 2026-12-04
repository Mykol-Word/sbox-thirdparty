// bc7enc replacement backed by Flint. Exports the three entry points s&box resolves (InitalizeModule - the
// misspelling is load bearing - GetProfile_BC7 and CompressBlocks) with the bc7e_compress_block_params layout,
// so it drops in for the BC7E build.
//
// GetProfile_BC7 fills the params as bc7e does and records the profile in a byte bc7e leaves unused, which tells
// CompressBlocks the level to encode at.
//
// CompressBlocksBulk takes the same arguments for a whole mip at once and encodes it on the GPU where there is one,
// else across the CPU's threads. The output is the same bytes either way.
#include "flint_bc7.h"
#include "flint_gpu.h"
#include <algorithm>
#include <atomic>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <thread>
#include <vector>

// bc7e_compress_block_params, field for field
struct Bc7eParams
{
	uint32_t m_max_partitions_mode[8];
	uint32_t m_weights[4];
	uint32_t m_uber_level;
	uint32_t m_refinement_passes;
	uint32_t m_mode4_rotation_mask;
	uint32_t m_mode4_index_mask;
	uint32_t m_mode5_rotation_mask;
	uint32_t m_uber1_mask;
	bool m_perceptual;
	bool m_pbit_search;
	bool m_mode6_only;
	uint8_t m_profile; // bc7e's m_unused0: the profile plus one, or 0 if GetProfile_BC7 didn't fill these params

	struct
	{
		uint32_t m_max_mode13_partitions_to_try;
		uint32_t m_max_mode0_partitions_to_try;
		uint32_t m_max_mode2_partitions_to_try;
		bool m_use_mode[7];
		bool m_unused1;
	} m_opaque_settings;

	struct
	{
		uint32_t m_max_mode7_partitions_to_try;
		uint32_t m_mode67_error_weight_mul[4];
		bool m_use_mode4;
		bool m_use_mode5;
		bool m_use_mode6;
		bool m_use_mode7;
		bool m_use_mode4_rotation;
		bool m_use_mode5_rotation;
		bool m_unused2;
		bool m_unused3;
	} m_alpha_settings;
};

static_assert( sizeof( Bc7eParams ) == 124, "BC7E params size changed" );
static_assert( offsetof( Bc7eParams, m_weights ) == 32, "BC7E weights moved" );
static_assert( offsetof( Bc7eParams, m_perceptual ) == 72, "BC7E flags moved" );
static_assert( offsetof( Bc7eParams, m_opaque_settings ) == 76, "BC7E opaque settings moved" );
static_assert( offsetof( Bc7eParams, m_alpha_settings ) == 96, "BC7E alpha settings moved" );

#if defined( _WIN32 )
	#define BC7ENC_EXPORT extern "C" __declspec( dllexport )
#else
	#define BC7ENC_EXPORT extern "C" __attribute__( ( visibility( "default" ) ) )
#endif

// Mirrors BC7_CompressionProfile_t. Flint's levels are the same numbers.
enum BC7ProfileLevel
{
	BC7_UltraFast = 0,
	BC7_VeryFast = 1,
	BC7_Fast = 2,
	BC7_Basic = 3,
	BC7_Slow = 4,
	BC7_VerySlow = 5,
	BC7_Slowest = 6,
};

// bc7e_compress_block_params_init
static void SetDefaults( Bc7eParams &params, bool perceptual )
{
	memset( &params, 0, sizeof( params ) );
	params.m_max_partitions_mode[0] = 16;
	params.m_max_partitions_mode[1] = 64;
	params.m_max_partitions_mode[2] = 64;
	params.m_max_partitions_mode[3] = 64;
	params.m_max_partitions_mode[7] = 64;

	params.m_perceptual = perceptual;
	if ( perceptual )
	{
		params.m_weights[0] = 128;
		params.m_weights[1] = 64;
		params.m_weights[2] = 16;
		params.m_weights[3] = 256;
	}
	else
	{
		for ( int c = 0; c < 4; c++ ) params.m_weights[c] = 1;
	}

	params.m_refinement_passes = 1;
	params.m_mode4_rotation_mask = 0xF;
	params.m_mode4_index_mask = 3;
	params.m_mode5_rotation_mask = 0xF;
	params.m_uber1_mask = 7;

	params.m_opaque_settings.m_max_mode13_partitions_to_try = 1;
	params.m_opaque_settings.m_max_mode0_partitions_to_try = 1;
	params.m_opaque_settings.m_max_mode2_partitions_to_try = 1;
	for ( int mode = 0; mode < 7; mode++ ) params.m_opaque_settings.m_use_mode[mode] = true;

	params.m_alpha_settings.m_max_mode7_partitions_to_try = 1;
	for ( int c = 0; c < 4; c++ ) params.m_alpha_settings.m_mode67_error_weight_mul[c] = 1;
	params.m_alpha_settings.m_use_mode4 = true;
	params.m_alpha_settings.m_use_mode5 = true;
	params.m_alpha_settings.m_use_mode6 = true;
	params.m_alpha_settings.m_use_mode7 = true;
	params.m_alpha_settings.m_use_mode4_rotation = true;
	params.m_alpha_settings.m_use_mode5_rotation = true;
}

static void SetOpaqueModes( Bc7eParams &params, bool mode0, bool mode2, bool mode3, bool mode4, bool mode5 )
{
	params.m_opaque_settings.m_use_mode[0] = mode0;
	params.m_opaque_settings.m_use_mode[2] = mode2;
	params.m_opaque_settings.m_use_mode[3] = mode3;
	params.m_opaque_settings.m_use_mode[4] = mode4;
	params.m_opaque_settings.m_use_mode[5] = mode5;
}

BC7ENC_EXPORT bool InitalizeModule()
{
	flint::Bc7Init();
	return true;
}

// Fills the params as bc7e's bc7e_compress_block_params_init_* functions do
BC7ENC_EXPORT void GetProfile_BC7( int profile, Bc7eParams *params, bool perceptual )
{
	SetDefaults( *params, perceptual );
	switch ( profile )
	{
	case BC7_UltraFast:
		params->m_mode6_only = true;
		params->m_alpha_settings.m_use_mode7 = false;
		params->m_mode4_rotation_mask = 1 + 4;
		params->m_mode5_rotation_mask = 1;
		break;

	case BC7_VeryFast:
		if ( perceptual ) SetOpaqueModes( *params, false, false, false, false, false );
		else SetOpaqueModes( *params, true, false, true, false, false );
		params->m_alpha_settings.m_use_mode5 = false;
		break;

	case BC7_Fast:
		if ( perceptual )
		{
			SetOpaqueModes( *params, false, false, false, false, false );
		}
		else
		{
			SetOpaqueModes( *params, false, false, true, false, false );
			params->m_opaque_settings.m_max_mode13_partitions_to_try = 2;
		}
		params->m_alpha_settings.m_use_mode5 = false;
		break;

	case BC7_Slow:
		params->m_alpha_settings.m_max_mode7_partitions_to_try = 2;
		params->m_pbit_search = true;
		break;

	case BC7_VerySlow:
		params->m_opaque_settings.m_max_mode13_partitions_to_try = 2;
		params->m_opaque_settings.m_max_mode0_partitions_to_try = 2;
		params->m_opaque_settings.m_max_mode2_partitions_to_try = 2;
		params->m_alpha_settings.m_max_mode7_partitions_to_try = 2;
		params->m_pbit_search = true;
		params->m_uber_level = 2;
		break;

	case BC7_Slowest:
		params->m_opaque_settings.m_max_mode13_partitions_to_try = 4;
		params->m_opaque_settings.m_max_mode0_partitions_to_try = 4;
		params->m_opaque_settings.m_max_mode2_partitions_to_try = 4;
		params->m_alpha_settings.m_max_mode7_partitions_to_try = 4;
		params->m_pbit_search = true;
		params->m_uber_level = 4;
		break;

	case BC7_Basic:
	default:
		if ( perceptual )
		{
			SetOpaqueModes( *params, false, false, false, false, false );
		}
		else
		{
			params->m_max_partitions_mode[1] = 32;
			params->m_max_partitions_mode[2] = 32;
			params->m_max_partitions_mode[3] = 32;
			params->m_max_partitions_mode[7] = 32;
			params->m_opaque_settings.m_use_mode[2] = false;
		}
		params->m_uber_level = 1;
		profile = BC7_Basic;
		break;
	}

	params->m_profile = (uint8_t)( profile + 1 );
}

static flint::Bc7Options ReadOptions( const Bc7eParams &params )
{
	// The profile GetProfile_BC7 recorded; params filled any other way get the basic profile
	const int profile = params.m_profile - 1;
	flint::Bc7Options options;
	options.level = profile >= BC7_UltraFast && profile <= BC7_Slowest ? profile : BC7_Basic;
	options.perceptual = params.m_perceptual;
	for ( int c = 0; c < 4; c++ ) options.weights[c] = params.m_weights[c];
	return options;
}

// Calls with at least this many blocks go to the GPU when there is one. The engine's calls are about 64 blocks, which
// the CPU finishes sooner than a GPU round trip would.
static const uint32_t kGpuMinBlocks = 4096;

BC7ENC_EXPORT void CompressBlocks( uint32_t nNumBlocks, uint64_t *pBlocks, const uint32_t *pPixelsRGBA, const Bc7eParams *pCompParams )
{
	const flint::Bc7Options options = ReadOptions( *pCompParams );
	if ( nNumBlocks >= kGpuMinBlocks && flint::GpuBc7EncodeBlocks( nNumBlocks, pBlocks, pPixelsRGBA, options ) ) return;
	flint::Bc7EncodeBlocks( nNumBlocks, pBlocks, pPixelsRGBA, options );
}

BC7ENC_EXPORT void CompressBlocksBulk( uint32_t nNumBlocks, uint64_t *pBlocks, const uint32_t *pPixelsRGBA, const Bc7eParams *pCompParams )
{
	const flint::Bc7Options options = ReadOptions( *pCompParams );
	if ( flint::GpuBc7EncodeBlocks( nNumBlocks, pBlocks, pPixelsRGBA, options ) ) return;

	// On the CPU: runs of 64 blocks, taken in turn by up to 16 threads
	const uint32_t runCount = ( nNumBlocks + 63 ) / 64;
	const unsigned threadCount = std::min( { std::thread::hardware_concurrency(), 16u, runCount } );
	std::atomic<uint32_t> nextRun{ 0 };
	auto encodeRuns = [&] {
		for ( uint32_t run = nextRun++; run < runCount; run = nextRun++ )
		{
			const uint32_t first = run * 64;
			flint::Bc7EncodeBlocks( std::min( 64u, nNumBlocks - first ), pBlocks + (size_t)first * 2, pPixelsRGBA + (size_t)first * 16, options );
		}
	};

	std::vector<std::thread> threads;
	for ( unsigned t = 1; t < threadCount; t++ ) threads.emplace_back( encodeRuns );
	encodeRuns();
	for ( std::thread &thread : threads ) thread.join();
}
