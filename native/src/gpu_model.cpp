#include "gpu_model.h"
#include <inferbridge/linux_model_execution_policy.h>
#include "inferbridge/native_harness_precision.h"
#include "inferbridge/native_harness_vulkan_initialization.h"

#include <array>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace marigold_native {
namespace {

}  // namespace

GpuModel::GpuModel(const SafeTensors& model, VulkanContext& context)
    : context_(context) {
    precision_ = inferbridge::native::require_supported_precision(
        inferbridge::native::requested_precision(),
        {true,
         context.supports_packed_int8_dot()},
        context.subgroup_size() == 32u
            ? inferbridge::native::Precision::fp16
            : inferbridge::native::Precision::fp32);
    const bool half_weights =
        inferbridge::native::uses_half_weights(precision_, context);
    tensors_.reserve(model.tensor_count());
    inferbridge::native_harness::batch_vulkan_initialization_uploads(
        context, model.tensor_names(),
        [&model](std::string_view name) {
            return model.tensor(name).elements * sizeof(float);
        },
        [&](std::string_view name) {
        const TensorView& source = model.tensor(name);
        if (source.elements >
            std::numeric_limits<std::size_t>::max() / sizeof(float)) {
            throw std::runtime_error(
                "model tensor is too large for this process: " +
                std::string(name));
        }
        const std::size_t bytes =
            static_cast<std::size_t>(source.elements) * sizeof(float);
        const bool int8_weight =
            precision_ == inferbridge::native::Precision::int8 &&
            source.rank == 2 && source.dimensions[1] % 4u == 0u;
        const bool packed_only = half_weights &&
            ((source.rank == 2 && source.dimensions[1] % 4 == 0) ||
             source.rank == 4);
        GpuTensor destination{
            packed_only ? VulkanBuffer{} : context.create_device_buffer(bytes),
            {},
            {},
            {},
            source.dimensions,
            source.rank,
            source.elements,
        };
        std::vector<float> converted(
            static_cast<std::size_t>(source.elements));
        for (std::uint64_t index = 0; index < source.elements; ++index) {
            converted[static_cast<std::size_t>(index)] = source.data[index];
        }
        if (!packed_only) context.upload(destination.buffer, converted.data(), bytes);
        if (int8_weight) {
            inferbridge::native::create_int8_weight_buffers(
                context, converted.data(),
                static_cast<std::size_t>(source.dimensions[0]),
                static_cast<std::size_t>(source.dimensions[1]),
                destination.int8_buffer, destination.int8_scales);
        }
        if (packed_only && !int8_weight) {
            destination.half_buffer =
                inferbridge::native::create_half_weight_buffer(
                    context, converted.data(),
                    static_cast<std::size_t>(source.elements));
        }
        if (!tensors_.emplace(name, std::move(destination)).second) {
            throw std::runtime_error(
                "duplicate GPU tensor name: " + std::string(name));
        }
        }, 64ull * 1024ull * 1024ull, context.subgroup_size() == 32u);
}

const GpuTensor& GpuModel::tensor(std::string_view name) const {
    const auto found = tensors_.find(name);
    if (found == tensors_.end()) {
        throw std::runtime_error(
            "GPU model is missing tensor: " + std::string(name));
    }
    return found->second;
}

void GpuModel::retain_transformer_precision(bool half_weight) {
    for (auto& entry : tensors_) {
        const std::string_view name = entry.first;
        if (name.rfind("pretrained.blocks.", 0) != 0 ||
            name.size() < 7 ||
            name.substr(name.size() - 7) != ".weight" ||
            (name.find(".attn.") == std::string_view::npos &&
             name.find(".mlp.") == std::string_view::npos)) {
            continue;
        }
        GpuTensor& tensor = entry.second;
        context_.discard(
            half_weight ? tensor.buffer : tensor.half_buffer);
    }
}

void GpuModel::retain_dpt_precision(bool half_weight) {
    for (auto& entry : tensors_) {
        const std::string_view name = entry.first;
        if (name.rfind("depth_head.", 0) != 0 ||
            name.size() < 7 ||
            name.substr(name.size() - 7) != ".weight") {
            continue;
        }
        GpuTensor& tensor = entry.second;
        context_.discard(
            half_weight ? tensor.buffer : tensor.half_buffer);
    }
}

}  // namespace marigold_native
