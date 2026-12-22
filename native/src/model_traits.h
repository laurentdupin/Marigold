#pragma once

// What sets Marigold apart from the other models of InferBridge's latent_diffusion
// family. Its model_settings.h documents the fields and includes this file.

namespace latent_diffusion {

inline constexpr ModelSettings model_settings{
    /* name */ "Marigold",
    /* harness_id */ "inferbridge.marigold.native",
    /* vulkan_profile_environment */ "MARIGOLD_VULKAN_PROFILE",
    /* dedicated_queue */ true,
    /* unet_file */ "diffusion_pytorch_model.fp16.safetensors",
    /* text_encoder_file */ "model.fp16.safetensors",
    /* separate_vae */ true,
    /* prompt_magic */ {'M', 'A', 'R', 'P', 'R', 'M', '0', '1'},
    /* prompt_tokens */ 2u,
    /* text_encoder_hash */ "bc1827c465450322616f06dea41596eac7d493f4e95904dcb51f0fc745c4e13f",
    /* task_embedding */ false,
    /* scheduled */ true,
    /* timesteps */ {999u, 0u},
    /* timestep_count */ 1,
    /* full_v1_checkpoint */ "marigold-v1-0",
    /* posterior_noise */ false,
    /* antialiased_rgb */ true,
    /* fixed_maximum */ true,
    /* default_long_edge */ 768u,
};

inline constexpr PromptIdentity prompt_identities[] = {
    // Consistency model
    {8u, false,
     "04a73502f7fd8fc5e59947b9df3b2266d71d6849",
     "953f1ea06169fc6c358b09ecc96a6ee32515e81540442d16239f82348ea62614",
     "a4302e1efa25f3a47ceb7536bc335715ad9d1f203e90c2d25507600d74006e89"},
    // Full v1
    {8u, true,
     "f4fc453d7d217cbe30ddcad3eb311d1ad9a11c4c",
     "da9c13e214461c2cf82e4a0f125d914976522e53806a54d508e30ea5b8cd67f2",
     "3e4c08995484ee61270175e9e7a072b66a6e4eeb5f0c266667fe1f45b90daf9a"},
};

}  // namespace latent_diffusion
