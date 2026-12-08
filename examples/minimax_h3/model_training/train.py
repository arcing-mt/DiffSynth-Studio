import torch, os, argparse, accelerate
from diffsynth.core import UnifiedDataset
from diffsynth.core.profiler import profile_scope
from diffsynth.core.musa_patch import apply_minimax_h3_musa_patch
from diffsynth.diffusion.fsdp2 import add_fsdp2_training_options, fsdp2_accelerator_kwargs, configure_fsdp2_training
from diffsynth.diffusion.minimax_h3_training import (
    MiniMaxH3SyntheticDataset, configure_h3_compile, configure_h3_fp32_modules,
    h3_env_enabled, shard_h3_fp32_modules,
)
from diffsynth.core.data.operators import LoadAudioWithTorchaudio, ToAbsolutePath
from diffsynth.utils.data.minimax_h3 import MiniMaxH3ReferenceLoader
from diffsynth.models.minimax_h3_dit import MiniMaxH3DiT
from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline, ModelConfig
from diffsynth.diffusion import *
os.environ["TOKENIZERS_PARALLELISM"] = "false"

MINIMAX_H3_FRAME_RATE = 24
MINIMAX_H3_TIME_DIVISION_FACTOR = 17
MINIMAX_H3_TIME_DIVISION_REMAINDER = 5


class MiniMaxH3TrainingModule(DiffusionTrainingModule):
    def __init__(
        self,
        model_paths=None, model_id_with_origin_paths=None,
        processor_path=None,
        trainable_models=None,
        lora_base_model=None, lora_target_modules="", lora_rank=32, lora_checkpoint=None,
        preset_lora_path=None, preset_lora_model=None,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
        extra_inputs=None,
        fp8_models=None,
        offload_models=None,
        quant_options=None,
        template_model_id_or_path=None,
        resume_from_checkpoint=None, remove_prefix_in_ckpt=None,
        silent_on_missing_audio=False,
        training_cfg_scale=1.0,
        audio_loss_weight=1.0,
        device="cpu",
        task="sft",
        torch_dtype=torch.bfloat16,
        synthetic_inputs=False,
        compile_blocks=False,
        compile_safe_norm=False,
        compile_safe_attention=False,
        activation_offload_layers=0,
        activation_gpu_layers=0,
        activation_offload_gib=8.0,
        fp32_adaln_index_backward=False,
    ):
        super().__init__()
        if training_cfg_scale < 1.0:
            raise ValueError("training_cfg_scale must be at least 1.0")
        self.training_cfg_scale = training_cfg_scale
        self.audio_loss_weight = audio_loss_weight
        self.synthetic_inputs = synthetic_inputs
        # Load models
        model_configs = self.parse_model_configs(model_paths, model_id_with_origin_paths, fp8_models=fp8_models, offload_models=offload_models, quant_options=quant_options, device=device)
        pipe_kwargs = {}
        if synthetic_inputs:
            pipe_kwargs["processor_config"] = None
        elif processor_path is not None:
            pipe_kwargs["processor_config"] = self.parse_path_or_model_id(processor_path)
        self.pipe = MiniMaxH3Pipeline.from_pretrained(torch_dtype=torch_dtype, device=device, model_configs=model_configs, **pipe_kwargs)
        configure_h3_fp32_modules(self.pipe.dit, model_configs)
        apply_minimax_h3_musa_patch(self.pipe.dit)
        self.pipe = self.load_training_template_model(self.pipe, template_model_id_or_path, use_gradient_checkpointing, use_gradient_checkpointing_offload)
        self.pipe = self.split_pipeline_units(
            task, self.pipe, trainable_models, lora_base_model,
            remove_unnecessary_params=True,
            force_remove_params_shared=("video_latents", "audio_latents"),
            force_remove_params_nega=("prompt_embeds", "text_token_tags", "packed") if training_cfg_scale == 1.0 else (),
        )
        self.resume_from_checkpoint(resume_from_checkpoint, remove_prefix_in_ckpt)
        # Training mode
        self.switch_pipe_to_training_mode(
            self.pipe, trainable_models,
            lora_base_model, lora_target_modules, lora_rank, lora_checkpoint,
            preset_lora_path, preset_lora_model,
            task=task,
        )
        if fp32_adaln_index_backward:
            if type(self.pipe.dit) is not MiniMaxH3DiT or getattr(self.pipe.dit, "vdn_enabled", False):
                raise ValueError("--fp32_adaln_index_backward requires the ordinary H3 DiT.")
            self.pipe.dit.fp32_adaln_index_backward = True
        self.cache_fa = bool(activation_offload_layers or activation_gpu_layers)
        if self.cache_fa:
            from diffsynth.core.attention.attention import ATTENTION_IMPLEMENTATION
            from diffsynth.core.gradient.minimax_h3_offload import H3ActivationOffload

            if task not in ("sft", "sft:train") or not use_gradient_checkpointing or use_gradient_checkpointing_offload:
                raise ValueError("H3 activation caching requires SFT with --use_gradient_checkpointing and checkpoint input offload disabled.")
            if compile_blocks or type(self.pipe.dit) is not MiniMaxH3DiT or getattr(self.pipe.dit, "vdn_enabled", False):
                raise ValueError("H3 activation caching currently supports eager ordinary MiniMaxH3DiT blocks.")
            if ATTENTION_IMPLEMENTATION != "torch":
                raise ValueError("Set DIFFSYNTH_ATTENTION_IMPLEMENTATION=torch before launching H3 activation caching.")
            self.pipe.dit._activation_offload = H3ActivationOffload(
                len(self.pipe.dit.blocks), activation_offload_layers, activation_gpu_layers, activation_offload_gib,
            )
            print(f"H3 Flash SDPA cache: first {activation_offload_layers} blocks on CPU, "
                  f"last {activation_gpu_layers} on GPU, pinned payload limit {activation_offload_gib:g} GiB/rank.")
        compiled = configure_h3_compile(
            self.pipe.dit,
            enabled=compile_blocks and task in ("sft", "sft:train"),
            safe_norm=compile_safe_norm,
            safe_attention=compile_safe_attention,
        )
        if compiled:
            print(f"MiniMax-H3 torch.compile: {compiled} regions, dynamic=False, "
                  f"safe_norm={compile_safe_norm}, safe_attention={compile_safe_attention}.")
        self.pipe.scheduler_audio.set_timesteps(1000, training=True)

        # Store other configs
        self.silent_on_missing_audio = silent_on_missing_audio
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.extra_inputs = extra_inputs.split(",") if extra_inputs is not None else []
        self.fp8_models = fp8_models
        self.task = task
        self.task_to_loss = {
            "sft:data_process": lambda pipe, *args: args,
            "sft": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchSFTMiniMaxH3AudioVideoLoss(
                pipe, training_cfg_scale=self.training_cfg_scale, audio_loss_weight=self.audio_loss_weight,
                inputs_nega=inputs_nega, **inputs_shared, **inputs_posi,
            ),
            "sft:train": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchSFTMiniMaxH3AudioVideoLoss(
                pipe, training_cfg_scale=self.training_cfg_scale, audio_loss_weight=self.audio_loss_weight,
                inputs_nega=inputs_nega, **inputs_shared, **inputs_posi,
            ),
        }

    def parse_extra_inputs(self, data, extra_inputs, inputs_shared):
        # First/last-frame conditioning is derived from the training video itself, following the
        # `input_image` / `end_image` convention used by the wanvideo series. The H3 pipeline takes
        # them as a `keyframes` list plus `keyframe_indices` in {0, -1}.
        keyframes, keyframe_indices = [], []
        for extra_input in extra_inputs:
            if extra_input == "input_image":
                keyframes.append(data["video"][0])
                keyframe_indices.append(0)
            elif extra_input == "end_image":
                keyframes.append(data["video"][-1])
                keyframe_indices.append(-1)
            else:
                inputs_shared[extra_input] = data[extra_input]
        if keyframes:
            inputs_shared["keyframes"] = keyframes
            inputs_shared["keyframe_indices"] = keyframe_indices
        # If no audio tracks in the video file, we use a silence tensor for training.
        if self.silent_on_missing_audio:
            if "input_audio" in extra_inputs and "input_audio" in inputs_shared and inputs_shared["input_audio"] is None:
                inputs_shared["input_audio"] = (torch.zeros((2, 800 * round(len(data["video"]) / 24 * 40))), 32000)
        return inputs_shared

    def get_pipeline_inputs(self, data):
        inputs_posi = {"prompt": data["prompt"]}
        inputs_nega = {"negative_prompt": " "}
        inputs_shared = {
            # Assume you are using this pipeline for inference,
            # please fill in the input parameters.
            "input_video": data["video"],
            "height": data["video"][0].size[1],
            "width": data["video"][0].size[0],
            "num_frames": len(data["video"]),
            "keyframes": None,
            "keyframe_indices": None,
            "references": None,
            "ref_image_short_edge": 2048,
            "ref_video_short_edge": 768, "ref_video_max_pixels": 768 * 1344,
            "imgvid_cond_noise_aug": self.pipe.imgvid_cond_noise_aug,
            "audio_cond_noise_aug": self.pipe.audio_cond_noise_aug,
            "tiled": True,
            "tile_size": 256,
            "tile_overlap": 64,
            # Please do not modify the following parameters
            # unless you clearly know what this will cause.
            # Reuse the pipeline's CFG preprocessing path to build unconditional
            # embeddings when CFG-aware training is enabled.
            "cfg_scale": self.training_cfg_scale,
            "seed": 42,
            "rand_device": "cpu",
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
        }
        inputs_shared = self.parse_extra_inputs(data, self.extra_inputs, inputs_shared)
        return inputs_shared, inputs_posi, inputs_nega

    def forward(self, data, inputs=None, return_loss_components=False):
        with profile_scope("diffsynth/prepare_inputs"):
            if inputs is None: inputs = self.get_pipeline_inputs(data)
        with profile_scope("diffsynth/transfer_to_device"):
            inputs = self.transfer_data_to_device(inputs, self.pipe.device, None if self.synthetic_inputs else self.pipe.torch_dtype)
        for unit in (() if self.synthetic_inputs else self.pipe.units):
            inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)
        with profile_scope("diffsynth/model_and_loss"):
            if self.cache_fa:
                # Split-training inputs may carry checkpoint flags from an older
                # data-processing run. Apply this run's explicit training policy.
                shared, posi, nega = inputs
                inputs = (dict(shared, use_gradient_checkpointing=True, use_gradient_checkpointing_offload=False), posi, nega)
            if return_loss_components:
                shared, posi, nega = inputs
                inputs = (dict(shared, return_loss_components=True), posi, nega)
            loss = self.task_to_loss[self.task](self.pipe, *inputs)
        return loss


def minimax_h3_parser():
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser = add_general_config(parser)
    parser = add_video_size_config(parser)
    parser = add_fsdp2_training_options(parser)
    # Synthetic inputs do not need a dataset directory; validate real data below.
    parser._option_string_actions["--dataset_base_path"].required = False
    parser.add_argument("--synthetic_inputs", action="store_true", help="Use fixed random video/audio latents and 256 text embeddings, at 24fps, without VAE/processor/reference data. dataset_repeat is the total sample count; requires dataset_num_workers=0.")
    parser.add_argument("--fp32_adaln_index_backward", action="store_true",
                        default=h3_env_enabled("MINIMAX_H3_FP32_INDEX_BACKWARD"),
                        help="Accumulate repeated BF16 AdaLN index gradients in FP32. Also set by MINIMAX_H3_FP32_INDEX_BACKWARD.")
    parser.add_argument("--flow_match_replay_seed", type=int, help="Replay H3 synthetic flow-matching draws by dataset index. With --enable_csv_log, also write global weighted losses per optimizer step to optimizer_loss.csv.")
    parser.add_argument("--activation_offload_layers", type=int, default=0, help="Offload native MUSA Flash SDPA results of the first N DiT blocks to pinned CPU memory. Requires eager checkpointing and DIFFSYNTH_ATTENTION_IMPLEMENTATION=torch.")
    parser.add_argument("--activation_gpu_layers", type=int, default=0, help="Keep Flash SDPA results of the last N DiT blocks on GPU. The middle blocks recompute.")
    parser.add_argument("--activation_offload_gib", type=float, default=8.0, help="Maximum live offloaded tensor payload in GiB per rank; segments over budget recompute. Allocator reservations can be larger.")
    parser.add_argument("--compile_blocks", action="store_true", help="Compile H3 transformer/token-refiner forwards and output AdaLN with torch.compile(dynamic=False) before FSDP wrapping. Training only; disabled by default.")
    parser.add_argument("--compile_safe_norm", action="store_true", help="Keep RMSNorm forwards outside H3 block compilation. Use with --compile_blocks when the backend has norm compiler issues.")
    parser.add_argument("--compile_safe_attention", action="store_true", help="Keep H3 attention backend calls outside block compilation. Use with --compile_blocks when the backend has attention compiler issues.")
    parser.add_argument("--processor_path", type=str, default=None, help="Path or `model_id:pattern` of the Qwen3-VL processor.")
    parser.add_argument("--initialize_model_on_cpu", default=False, action="store_true", help="Whether to initialize models on CPU.")
    parser.add_argument("--silent_on_missing_audio", default=False, action="store_true", help="Whether to use silent audio as a fallback when no audio track is present in the video data.")
    parser.add_argument("--training_cfg_scale", type=float, default=1.0, help="Inverse-CFG scale for preserving MiniMax-H3 guidance distillation during fine-tuning. Values greater than 1 enable a no-grad unconditional branch. Set MINIMAX_H3_ZERO_TARGET_LOSS=0 for flow-matching training.")
    parser.add_argument("--audio_loss_weight", type=float, default=1.0, help="Audio weight for flow-matching loss (MINIMAX_H3_ZERO_TARGET_LOSS=0). Ignored by the default unweighted zero-target loss. 0 excludes the audio loss while still forwarding the audio stream.")
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="Gradient clipping threshold for FSDP2 training. Set to 0 to disable. DeepSpeed uses its own configuration.")
    parser.add_argument("--disable_model_save", default=False, action="store_true", help="Disable all model checkpoint saves, including epoch/end-of-training saves and state-dict gathering. Configured logs/profiles and preprocessing caches are unaffected.")
    return parser


def minimax_h3_accelerator(args):
    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        kwargs_handlers=[accelerate.DistributedDataParallelKwargs(find_unused_parameters=args.find_unused_parameters)],
        **fsdp2_accelerator_kwargs(args),
    )
    configure_fsdp2_training(accelerator, args)
    return accelerator


def make_dataset(args):
    video_processor = UnifiedDataset.default_video_operator(
        base_path=args.dataset_base_path,
        max_pixels=args.max_pixels,
        height=args.height,
        width=args.width,
        height_division_factor=32,
        width_division_factor=32,
        num_frames=args.num_frames,
        time_division_factor=MINIMAX_H3_TIME_DIVISION_FACTOR,
        time_division_remainder=MINIMAX_H3_TIME_DIVISION_REMAINDER,
        frame_rate=MINIMAX_H3_FRAME_RATE,
        fix_frame_rate=True,
    )
    return UnifiedDataset(
        base_path=args.dataset_base_path,
        metadata_path=args.dataset_metadata_path,
        repeat=args.dataset_repeat,
        data_file_keys=args.data_file_keys.split(","),
        main_data_operator=video_processor,
        special_operator_map={
            "input_audio": ToAbsolutePath(args.dataset_base_path) >> LoadAudioWithTorchaudio(
                num_frames=args.num_frames,
                time_division_factor=MINIMAX_H3_TIME_DIVISION_FACTOR,
                time_division_remainder=MINIMAX_H3_TIME_DIVISION_REMAINDER,
                frame_rate=MINIMAX_H3_FRAME_RATE,
                fix_frame_rate=True,
            ),
            "references": MiniMaxH3ReferenceLoader(
                base_path=args.dataset_base_path,
                height=args.height,
                width=args.width,
                max_pixels=args.max_pixels,
                num_frames=args.num_frames,
                frame_rate=MINIMAX_H3_FRAME_RATE,
            ),
        }
    )


if __name__ == "__main__":
    parser = minimax_h3_parser()
    args = parser.parse_args()
    if args.flow_match_replay_seed is not None and not args.synthetic_inputs:
        parser.error("--flow_match_replay_seed requires --synthetic_inputs.")
    if args.synthetic_inputs:
        if args.task != "sft:train" or args.dataset_num_workers != 0 or args.training_cfg_scale != 1.0:
            parser.error("--synthetic_inputs requires --task sft:train, --dataset_num_workers 0 and --training_cfg_scale 1.")
    elif not args.dataset_base_path:
        parser.error("--dataset_base_path is required without --synthetic_inputs.")
    if not args.synthetic_inputs and args.num_frames % MINIMAX_H3_TIME_DIVISION_FACTOR != MINIMAX_H3_TIME_DIVISION_REMAINDER:
        raise ValueError(
            f"--num_frames must be {MINIMAX_H3_TIME_DIVISION_FACTOR}n+{MINIMAX_H3_TIME_DIVISION_REMAINDER} "
            f"(e.g. 39, 56, 124) so it lands on the video VAE's temporal grouping, got {args.num_frames}."
        )
    accelerator = minimax_h3_accelerator(args)
    if args.flow_match_replay_seed is not None:
        accelerate.utils.set_seed(args.flow_match_replay_seed % (2**32))
    if args.synthetic_inputs:
        dataset = MiniMaxH3SyntheticDataset(
            args.height, args.width, args.num_frames, args.dataset_repeat,
            world_size=accelerator.num_processes, accumulation=args.gradient_accumulation_steps,
            device=accelerator.device, flow_match_replay_seed=args.flow_match_replay_seed,
            dtype=accelerator.diffsynth_fsdp2_options.computation_dtype if getattr(accelerator, "is_fsdp2", False) else torch.bfloat16,
            use_gradient_checkpointing=args.use_gradient_checkpointing,
            use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        )
        if accelerator.is_main_process:
            print(f"Synthetic H3: {args.width}x{args.height}, {args.num_frames} frames @24fps; "
                  f"video={dataset.video_tokens}, text={dataset.text_tokens}, audio={dataset.audio_tokens}, total={dataset.seq_len} tokens.")
    else:
        dataset = make_dataset(args)
    model = MiniMaxH3TrainingModule(
        torch_dtype=accelerator.diffsynth_fsdp2_options.computation_dtype if getattr(accelerator, "is_fsdp2", False) else torch.bfloat16,
        synthetic_inputs=args.synthetic_inputs,
        activation_offload_layers=args.activation_offload_layers,
        activation_gpu_layers=args.activation_gpu_layers,
        activation_offload_gib=args.activation_offload_gib,
        fp32_adaln_index_backward=args.fp32_adaln_index_backward,
        compile_blocks=args.compile_blocks,
        compile_safe_norm=args.compile_safe_norm,
        compile_safe_attention=args.compile_safe_attention,
        model_paths=args.model_paths,
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        processor_path=args.processor_path,
        trainable_models=args.trainable_models,
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        lora_checkpoint=args.lora_checkpoint,
        preset_lora_path=args.preset_lora_path,
        preset_lora_model=args.preset_lora_model,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs,
        fp8_models=args.fp8_models,
        offload_models=args.offload_models,
        quant_options=args.quant_options,
        template_model_id_or_path=args.template_model_id_or_path,
        resume_from_checkpoint=args.resume_from_checkpoint,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        silent_on_missing_audio=args.silent_on_missing_audio,
        training_cfg_scale=args.training_cfg_scale,
        audio_loss_weight=args.audio_loss_weight,
        task=args.task,
        device="cpu" if (args.initialize_model_on_cpu or args.enable_model_cpu_offload) else accelerator.device,
    )
    shard_h3_fp32_modules(model, accelerator)
    model_logger = ModelLogger(
        args.output_path,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        enable_tensorboard_log=args.enable_tensorboard_log,
        enable_swanlab_log=args.enable_swanlab_log,
        swanlab_project=args.swanlab_project,
        enable_wandb_log=args.enable_wandb_log,
        wandb_project=args.wandb_project,
        enable_csv_log=args.enable_csv_log,
        disable_model_save=args.disable_model_save,
    )
    launcher_map = {
        "sft:data_process": launch_data_process_task,
        "sft": launch_training_task,
        "sft:train": launch_training_task,
    }
    launcher_map[args.task](accelerator, dataset, model, model_logger, args=args)
    # Temporary compatibility workaround for the current MUSA environment
    # (torch_musa 2.7.1 / libmusart 4.3.8): live MCCL watchdogs can race with
    # runtime teardown, causing invalid device ordinal / initialization error.
    # The pre-save barrier does not wait for rank 0's file write to finish.
    # After normal task completion, wait for saving, then shut down process groups
    # before interpreter exit. A barrier alone does not stop the watchdogs.
    accelerator.wait_for_everyone()
    accelerator.end_training()
