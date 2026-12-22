cmake_minimum_required(VERSION 3.21)
project(marigold_native LANGUAGES C CXX)
set(INFERBRIDGE_NATIVE_SUPPORT_DIR "" CACHE PATH
    "InferBridge native harness SDK directory")
if(NOT EXISTS "${INFERBRIDGE_NATIVE_SUPPORT_DIR}/InferBridgeNativeHarnessSupport.cmake")
    message(FATAL_ERROR
        "INFERBRIDGE_NATIVE_SUPPORT_DIR must identify the InferBridge native harness SDK")
endif()
include("${INFERBRIDGE_NATIVE_SUPPORT_DIR}/InferBridgeNativeHarnessSupport.cmake")
link_libraries(InferBridge::NativeHarnessSupport)

# The code is shared with the other latent diffusion depth models.
include("${INFERBRIDGE_FAMILIES_DIR}/latent_diffusion/latent_diffusion.cmake")
latent_diffusion_native_model(marigold SEPARATE_VAE)
