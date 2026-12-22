#include <inferbridge/linux_model_execution_policy.h>
#include "operators.h"

#include <inferbridge/vulkan/operators/convolution_shaders.h>
#include <inferbridge/vulkan/operators/attention_shaders.h>
#include <inferbridge/vulkan/operators/linear_shaders.h>
#include "add_scaled_spv.h"
#include "add_spv.h"
#include "add_position_spv.h"
#include "bilinear_align_true_spv.h"
#include "bilinear_align_true_image_spv.h"
#include "gelu_spv.h"
#include "layer_norm_spv.h"
#include "linear_spv.h"
#include "linear16_spv.h"
#include "linear_vec8_spv.h"
#include "inferbridge/native_harness_precision.h"
#include "prepare_tokens_spv.h"
#include "position_bicubic_spv.h"
#include "project_tokens_spv.h"
#include "project_tokens_half_spv.h"
#include "relu_spv.h"
#include "group_norm_spv.h"
#include "silu_spv.h"
#include "nearest_spv.h"
#include "concatenate_spv.h"
#include "add_channel_spv.h"
#include "nchw_tokens_spv.h"
#include "geglu_spv.h"
#include "preprocess_rgb_spv.h"
#include "preprocess_texture_spv.h"
#include "seeded_noise_spv.h"
#include "posterior_sample_spv.h"
#include "scale_values_spv.h"
#include "depth_output_spv.h"
#include "depth_minimum_spv.h"
#include "normalize_depth_spv.h"
#include "depth_to_image_spv.h"
#include "scheduler_target_spv.h"
#include "ddim_step_spv.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace marigold_native {
#include <inferbridge/vulkan/operators/patch_embedding.h>
#include <inferbridge/vulkan/operators/reduce_range.h>
namespace {

std::uint32_t divide_up(std::uint32_t value, std::uint32_t divisor) {
    return (value + divisor - 1) / divisor;
}

// Separate-input attention tiles retained by Lotus 19b40d5 / 247de48.
// Use a distinct pipeline so the existing fused-QKV BMM contract is unchanged.

void require_bytes(
    const VulkanBuffer& buffer,
    std::uint64_t elements,
    const char* name) {
    if (elements > std::numeric_limits<std::uint64_t>::max() / sizeof(float) ||
        buffer.size() < elements * sizeof(float)) {
        throw std::invalid_argument(
            std::string(name) + " Vulkan buffer is too small");
    }
}

void require_half_elements(
    const VulkanBuffer& buffer,
    std::uint64_t elements,
    const char* name) {
    const std::uint64_t words = (elements + 1) / 2;
    if (words > std::numeric_limits<std::uint64_t>::max() /
            sizeof(std::uint32_t) ||
        buffer.size() < words * sizeof(std::uint32_t)) {
        throw std::invalid_argument(
            std::string(name) + " packed-half Vulkan buffer is too small");
    }
}

}  // namespace

VulkanOperators::VulkanOperators(VulkanContext& context)
    : context_(context),
      convolution_(context, INFERBRIDGE_CONVOLUTION_SHADERS(marigold)),
      linear_kernels_(context, INFERBRIDGE_LINEAR_SHADERS(marigold)),
      attention_kernels_(context, INFERBRIDGE_ATTENTION_SHADERS(marigold)),
      linear_(context.create_pipeline(
          marigold_linear_spv, marigold_linear_spv_size, 4, 12)),
      linear16_(context.create_pipeline(
          marigold_linear16_spv, marigold_linear16_spv_size, 4, 12)),
      linear_vec8_(context.create_pipeline(
          marigold_linear_vec8_spv,
          marigold_linear_vec8_spv_size,
          4,
          12)),
      gelu_(context.create_pipeline(
          marigold_gelu_spv, marigold_gelu_spv_size, 2, 4)),
      layer_norm_(context.create_pipeline(
          marigold_layer_norm_spv, marigold_layer_norm_spv_size, 4, 12)),
      add_scaled_(context.create_pipeline(
          marigold_add_scaled_spv, marigold_add_scaled_spv_size, 4, 8)),
      prepare_tokens_(context.create_pipeline(
          marigold_prepare_tokens_spv,
          marigold_prepare_tokens_spv_size,
          2,
          sizeof(PatchRowsParameters))),
      position_bicubic_(context.create_pipeline(
          marigold_position_bicubic_spv,
          marigold_position_bicubic_spv_size,
          {
              VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
              VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
              VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
              VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
              VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
          },
          0)),
      add_position_(context.create_pipeline(
          marigold_add_position_spv,
          marigold_add_position_spv_size,
          4,
          20)),
      add_(context.create_pipeline(
          marigold_add_spv, marigold_add_spv_size, 3, 4)),
      project_tokens_(context.create_pipeline(
          marigold_project_tokens_spv,
          marigold_project_tokens_spv_size,
          4,
          20)),
      project_tokens_half_(context.create_pipeline(
          marigold_project_tokens_half_spv,
          marigold_project_tokens_half_spv_size,
          4,
          20)),
      bilinear_align_true_(context.create_pipeline(
          marigold_bilinear_align_true_spv,
          marigold_bilinear_align_true_spv_size,
          2,
          24)),
      bilinear_align_true_image_(context.create_pipeline(
          marigold_bilinear_align_true_image_spv,
          marigold_bilinear_align_true_image_spv_size,
          {
              VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
              VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
          },
          16)),
      relu_(context.create_pipeline(
          marigold_relu_spv, marigold_relu_spv_size, 2, 4)),
      group_norm_(context.create_pipeline(
          marigold_group_norm_spv, marigold_group_norm_spv_size, 5, 28)),
      silu_(context.create_pipeline(
          marigold_silu_spv, marigold_silu_spv_size, 1, 4)),
      nearest_(context.create_pipeline(
          marigold_nearest_spv, marigold_nearest_spv_size, 2, 20)),
      concatenate_(context.create_pipeline(
          marigold_concatenate_spv, marigold_concatenate_spv_size, 3, 8)),
      add_channel_(context.create_pipeline(
          marigold_add_channel_spv, marigold_add_channel_spv_size, 2, 8)),
      nchw_tokens_(context.create_pipeline(
          marigold_nchw_tokens_spv, marigold_nchw_tokens_spv_size, 2, 12)),
      geglu_(context.create_pipeline(
          marigold_geglu_spv, marigold_geglu_spv_size, 2, 8)),
      preprocess_rgb_(context.create_pipeline(
          marigold_preprocess_rgb_spv, marigold_preprocess_rgb_spv_size, 2, 8)),
      preprocess_texture_(context.create_pipeline(
          marigold_preprocess_texture_spv,
          marigold_preprocess_texture_spv_size,
          {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
           VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, 16)),
      seeded_noise_(context.create_pipeline(
          marigold_seeded_noise_spv, marigold_seeded_noise_spv_size, 1, 12)),
      posterior_sample_(context.create_pipeline(
          marigold_posterior_sample_spv,
          marigold_posterior_sample_spv_size, 3, 4)),
      scale_values_(context.create_pipeline(
          marigold_scale_values_spv, marigold_scale_values_spv_size, 1, 8)),
      depth_output_(context.create_pipeline(
          marigold_depth_output_spv, marigold_depth_output_spv_size, 2, 16)),
      depth_minimum_(context.create_pipeline(
          marigold_depth_minimum_spv, marigold_depth_minimum_spv_size, 2, sizeof(ReduceRangeParameters))),
      normalize_depth_(context.create_pipeline(
          marigold_normalize_depth_spv, marigold_normalize_depth_spv_size, 2, 4)),
      depth_to_image_(context.create_pipeline(
          marigold_depth_to_image_spv, marigold_depth_to_image_spv_size,
          {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
           VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, 8)),
      scheduler_target_(context.create_pipeline(
          marigold_scheduler_target_spv,
          marigold_scheduler_target_spv_size, 2, 4)),
      ddim_step_(context.create_pipeline(
          marigold_ddim_step_spv,
          marigold_ddim_step_spv_size, 3, 12)) {
    linear_.set_debug_name("linear");
    linear16_.set_debug_name("linear16");
    linear_vec8_.set_debug_name("linear_vec8");
    gelu_.set_debug_name("gelu");
    layer_norm_.set_debug_name("layer_norm");
    add_scaled_.set_debug_name("add_scaled");
    prepare_tokens_.set_debug_name("prepare_tokens");
    position_bicubic_.set_debug_name("position_bicubic");
    add_position_.set_debug_name("add_position");
    add_.set_debug_name("add");
    project_tokens_.set_debug_name("project_tokens");
    project_tokens_half_.set_debug_name(
        "project_tokens_half");
    bilinear_align_true_.set_debug_name(
        "bilinear_align_true");
    bilinear_align_true_image_.set_debug_name(
        "bilinear_align_true_image");
    relu_.set_debug_name("relu");
    group_norm_.set_debug_name("group_norm");
    silu_.set_debug_name("silu");
    nearest_.set_debug_name("nearest");
    concatenate_.set_debug_name("concatenate");
    add_channel_.set_debug_name("add_channel");
    nchw_tokens_.set_debug_name("nchw_tokens");
    geglu_.set_debug_name("geglu");
    preprocess_rgb_.set_debug_name("preprocess_rgb");
    preprocess_texture_.set_debug_name("preprocess_texture");
    seeded_noise_.set_debug_name("seeded_noise");
    posterior_sample_.set_debug_name("posterior_sample");
    scale_values_.set_debug_name("scale_values");
    depth_output_.set_debug_name("depth_output");
    depth_minimum_.set_debug_name("depth_minimum");
    normalize_depth_.set_debug_name("normalize_depth");
    depth_to_image_.set_debug_name("depth_to_image");
    scheduler_target_.set_debug_name("scheduler_target");
    ddim_step_.set_debug_name("ddim_step");
}

#include <inferbridge/vulkan/operators/vulkan_operators_linear_int8.h>

#include <inferbridge/vulkan/operators/vulkan_operators_linear_variant_2.h>

#include <inferbridge/vulkan/operators/vulkan_operators_layer_norm_variant_1.h>

#include <inferbridge/vulkan/operators/vulkan_operators_add_scaled.h>

#include <inferbridge/vulkan/operators/vulkan_operators_attention_head64.h>

#include <inferbridge/vulkan/operators/vulkan_operators_prepare_tokens.h>

#include <inferbridge/vulkan/operators/vulkan_operators_project_tokens_variant_1.h>

#include <inferbridge/vulkan/operators/vulkan_operators_conv2d.h>

#include <inferbridge/vulkan/operators/vulkan_operators_conv2d_asymmetric.h>

#include <inferbridge/vulkan/operators/vulkan_operators_conv_transpose_nonoverlap.h>

#include <inferbridge/vulkan/operators/vulkan_operators_bilinear_align_true_variant_1.h>

#include <inferbridge/vulkan/operators/vulkan_operators_bilinear_align_true_image.h>

#include <inferbridge/vulkan/operators/vulkan_operators_relu.h>

#include <inferbridge/vulkan/operators/vulkan_operators_add.h>

#include <inferbridge/vulkan/operators/vulkan_operators_group_norm.h>

#include <inferbridge/vulkan/operators/vulkan_operators_silu.h>

#include <inferbridge/vulkan/operators/vulkan_operators_nearest.h>

#include <inferbridge/vulkan/operators/vulkan_operators_concatenate.h>

#include <inferbridge/vulkan/operators/vulkan_operators_add_channel.h>

#include <inferbridge/vulkan/operators/vulkan_operators_nchw_tokens.h>

#include <inferbridge/vulkan/operators/vulkan_operators_geglu.h>


#include <inferbridge/vulkan/operators/vulkan_operators_attention_separate.h>

#include <inferbridge/vulkan/operators/vulkan_operators_preprocess_rgb.h>

void VulkanOperators::preprocess_texture(
    VulkanBuffer& output, const VulkanImage& input,
    std::uint32_t source_width, std::uint32_t source_height,
    std::uint32_t target_width, std::uint32_t target_height) {
    require_bytes(output, std::uint64_t(target_width) * target_height * 3,
                  "texture preprocessing output");
    struct Parameters { std::uint32_t source_width, source_height, target_width, target_height; }
        parameters{source_width, source_height, target_width, target_height};
    context_.dispatch_image_to_buffer(
        preprocess_texture_, input, output, &parameters, sizeof(parameters),
        divide_up(target_width, 16), divide_up(target_height, 16));
}

void VulkanOperators::seeded_noise(
    VulkanBuffer& noise, std::uint32_t count, std::uint64_t seed) {
    require_bytes(noise, count, "seeded noise");
    struct Parameters { std::uint32_t count, seed_low, seed_high; }
        parameters{count, static_cast<std::uint32_t>(seed),
                   static_cast<std::uint32_t>(seed >> 32u)};
    context_.dispatch(seeded_noise_, {&noise}, &parameters, sizeof(parameters),
                      divide_up(count, 256));
}

#include <inferbridge/vulkan/operators/vulkan_operators_posterior_sample.h>

#include <inferbridge/vulkan/operators/vulkan_operators_scale_values.h>

#include <inferbridge/vulkan/operators/vulkan_operators_depth_output.h>

void VulkanOperators::normalize_depth(
    VulkanBuffer& depth, std::uint32_t count) {
    require_bytes(depth, count, "depth normalization");
    VulkanBuffer range = context_.create_device_buffer(2 * sizeof(float));
    reduce_range(context_, depth_minimum_, depth, range, count);
    context_.dispatch(normalize_depth_, {&depth, &range}, &count, sizeof(count),
                      divide_up(count, 256));
}

#include <inferbridge/vulkan/operators/vulkan_operators_depth_to_image.h>

void VulkanOperators::scheduler_target(
    VulkanBuffer& prediction, const VulkanBuffer& noise,
    std::uint32_t count) {
    require_bytes(prediction, count, "scheduler prediction");
    require_bytes(noise, count, "scheduler noise");
    context_.dispatch(
        scheduler_target_, {&prediction, &noise}, &count, sizeof(count),
        divide_up(count, 256));
}

void VulkanOperators::ddim_step(
    VulkanBuffer& output,
    const VulkanBuffer& prediction,
    const VulkanBuffer& sample,
    std::uint32_t count,
    float alpha,
    float previous_alpha) {
    require_bytes(output, count, "DDIM output");
    require_bytes(prediction, count, "DDIM prediction");
    require_bytes(sample, count, "DDIM sample");
    struct Parameters {
        std::uint32_t count;
        float alpha;
        float previous_alpha;
    } parameters{count, alpha, previous_alpha};
    context_.dispatch(
        ddim_step_, {&output, &prediction, &sample},
        &parameters, sizeof(parameters), divide_up(count, 256));
}

}  // namespace marigold_native
