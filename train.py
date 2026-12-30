#!/usr/bin/env python
"""
RL Training Script for ACC Elegant Simulations

This script trains a DDPG agent to optimize ACC beamline parameters.
It supports configuration via YAML/JSON files and command-line overrides.

Usage:
    # Basic usage with default config.json
    python train.py

    # Check installation and external dependencies
    python train.py --check-setup

    # Override specific parameters
    python train.py --training.n_episodes 100 --training.cpu true

    # Evaluate only
    python train.py --mode evaluate --eval-episodes 5

For more examples:
    python train.py --help
"""

import csv
import hashlib
import json
import sys
import os

from runtime_checks import (
    SetupError,
    dependency_versions,
    require_supported_python,
    validate_runtime_config,
)

require_supported_python()

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import tempfile
import logging
from pathlib import Path
from typing import Optional, Tuple, Dict, Any

import torch

# Set temp directory before any torch imports
tempfile.tempdir = '/tmp'

from config_manager import ConfigManager, parse_args, load_config, merge_configs
from rl_framework.Utils import set_seed

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def print_environment_info():
    """Print information about the current Python environment"""
    python_prefix = Path(sys.prefix).resolve()
    if (python_prefix / "conda-meta").is_dir():
        conda_env_name = python_prefix.name
        conda_env_path = str(python_prefix)
    else:
        conda_env_name = None
        conda_env_path = None

    logger.info("=" * 80)
    logger.info("ENVIRONMENT INFORMATION")
    logger.info("=" * 80)
    
    if conda_env_name:
        logger.info(f"Conda Environment: {conda_env_name}")
    if conda_env_path:
        logger.info(f"Conda Path: {conda_env_path}")
    
    logger.info(f"Python Version: {sys.version}")
    logger.info(f"Python Executable: {sys.executable}")
    logger.info(f"Working Directory: {os.getcwd()}")
    logger.info("=" * 80)


class RLConfig:
    """Configuration class for RL training"""

    def __init__(self, config_dict: Dict[str, Any]):
        """
        Initialize configuration from dictionary
        
        Args:
            config_dict: Dictionary with configuration values
        """
        # Store raw config
        self._config = config_dict

        # Platform and Path configuration
        platform_cfg = config_dict.get('platform', {})
        self.os_type = platform_cfg.get('os_type', 'darwin').lower()
        self.elegant_path = platform_cfg.get('elegant_path', '')
        self.sdds_path = platform_cfg.get('sdds_path', '')

        # Training Configuration (must be loaded first to get seed)
        train_cfg = config_dict.get('training', {})
        self.seed = train_cfg.get('seed', 0)
        self.cpu = train_cfg.get('cpu', False)
        self.load_model = train_cfg.get('load_model', False)
        # "last" = resume from ddpg_checkpoint_last.pth; "best" = load ddpg_actor_best.pth
        self.load_model_tag = str(train_cfg.get('load_model_tag', 'last')).lower()
        if self.load_model_tag in ('latest',):
            self.load_model_tag = 'last'
        if self.load_model_tag not in ('last', 'best'):
            raise ValueError(
                f"Invalid training.load_model_tag={self.load_model_tag!r}; "
                "expected 'last' (or 'latest') or 'best'"
            )
        self.n_episodes = train_cfg.get('n_episodes', 10)
        self.max_steps = train_cfg.get('max_steps', None)
        self.greedy = train_cfg.get('greedy', 0.05)
        self.greedy_end = train_cfg.get('greedy_end', 0.05)
        if not 0 <= float(self.greedy_end) <= float(self.greedy):
            raise ValueError(
                'training.greedy_end must be between 0 and training.greedy'
            )

        # Substitute {seed} placeholders in all configuration values
        self._substitute_seed_placeholders()

        # Experiment identity keeps controlled runs isolated even when they
        # deliberately share the same random seed.
        experiment_cfg = config_dict.get('experiment', {})
        self.experiment_id = str(
            experiment_cfg.get('id', f'seed_{self.seed}')
        )
        self.experiment_title = str(
            experiment_cfg.get('title', self.experiment_id)
        )

        # Historical actor migration is intentionally separate from ordinary
        # checkpoint resume.  A transfer run starts with a fresh critic,
        # optimizer state, replay buffer, and counters.
        transfer_cfg = config_dict.get('transfer', {})
        self.transfer_enabled = bool(transfer_cfg.get('enabled', False))
        self.transfer_actor_checkpoint = transfer_cfg.get('actor_checkpoint')
        self.transfer_reward_critic_checkpoint = transfer_cfg.get(
            'reward_critic_checkpoint'
        )
        self.transfer_old_observation_size = int(
            transfer_cfg.get('old_observation_size', 57)
        )
        self.transfer_copy_action_indices = tuple(
            int(index) for index in transfer_cfg.get('copy_action_indices', [0])
        )
        self.transfer_report_path = str(
            transfer_cfg.get(
                'report_path',
                f'pilot_reports/initialization_{self.experiment_id}.json',
            )
        )
        if self.transfer_enabled and not self.transfer_actor_checkpoint:
            raise ValueError(
                'transfer.enabled=true requires transfer.actor_checkpoint'
            )
        if self.transfer_enabled and self.load_model:
            raise ValueError(
                'Actor transfer and training.load_model cannot be enabled together'
            )

        # Simulation Configuration
        sim_cfg = config_dict.get('simulation', {})
        self.override_dynamic_command = sim_cfg.get('override_dynamic_command', False)
        self.overridden_command = sim_cfg.get('overridden_command', 'srun -n 2 Pelegant')
        self.input_beamline_file = sim_cfg.get('input_beamline_file', 'machine.lte')
        self.input_beam_file = sim_cfg.get('input_beam_file', 'track')
        self.output_beamline_file = sim_cfg.get('output_beamline_file', 'updated_machine.lte')
        self.beamline_name = sim_cfg.get('beamline_name', 'machine')
        self.elegant_input_filename = sim_cfg.get('elegant_input_filename', 'elegant_input.lte')

        # Environment Configuration
        env_cfg = config_dict.get('environment', {})
        self.stage = env_cfg.get('stage', None)
        self.n_bins = env_cfg.get('n_bins', 5)
        self.reset_specific_keys_bool = env_cfg.get('reset_specific_keys_bool', False)
        self.reset_keys = env_cfg.get(
            'reset_keys', ['HKICK', 'VKICK', 'FSE']
        )
        self.init_num_particles = env_cfg.get('init_num_particles', 1000)
        self.set_initial_particles = env_cfg.get('set_initial_particles', True)
        self.validate_generated_lattice = env_cfg.get(
            'validate_generated_lattice', True
        )

        # Optional regional-constraint contract.  Parsing here catches vector,
        # budget, and preview-usage errors before Elegant is launched; the
        # wrapper later resolves and validates the requested lattice location.
        from rl_framework.constraint_region import parse_constraint_spec
        self.optimization_config = dict(config_dict.get('optimization', {}))
        self.constraint_spec = parse_constraint_spec(self.optimization_config)
        self.optimization_mode = self.constraint_spec.mode

        # Replay Buffer Configuration
        buffer_cfg = config_dict.get('buffer', {})
        self.load_buffer_bool = buffer_cfg.get('load_buffer_bool', False)
        self.load_buffer_filepath = buffer_cfg.get('load_buffer_filepath', 'DDPG_bigbeamline_buffer.pkl')
        self.save_buffer_filepath = buffer_cfg.get('save_buffer_filepath', 'rbBig_beamline_original.pkl')
        if self.transfer_enabled and self.load_buffer_bool:
            raise ValueError('Actor transfer requires a fresh replay buffer')

        # Agent Configuration (DDPG)
        agent_cfg = config_dict.get('agent', {})
        self.agent_type = agent_cfg.get('agent_type', 'DDPG')
        self.alpha = agent_cfg.get('alpha', 1e-4)
        self.beta = agent_cfg.get('beta', 1e-3)
        self.batch_size = agent_cfg.get('batch_size', 128)
        self.gamma = agent_cfg.get('gamma', 0.99)
        self.tau = agent_cfg.get('tau', 0.005)
        self.max_size = agent_cfg.get('max_size', 1000000)
        self.noise_type = agent_cfg.get('noise_type', 'gaussian')
        self.log_interval = agent_cfg.get('log_interval', 100)
        self.eval_interval = agent_cfg.get('eval_interval', 1000)
        self.convert = agent_cfg.get('convert', True)
        self.lagrangian_config = dict(agent_cfg.get('lagrangian', {}))
        if self.constraint_spec.enabled:
            if self.lagrangian_config.get("staged"):
                from lk6_v5.staged import configured_failure_handling, configured_transmission_floor
                configured_transmission_floor(self.lagrangian_config["staged"])
                configured_failure_handling(self.lagrangian_config["staged"])
            self.lagrangian_config.setdefault(
                'budgets', list(self.constraint_spec.budgets)
            )
            self.lagrangian_config.setdefault(
                'cost_discount', self.constraint_spec.cost_discount
            )
        protection_cfg = dict(agent_cfg.get('actor_protection', {}))
        self.actor_protection = {
            'enabled': bool(protection_cfg.get('enabled', False)),
            'critic_only_updates': int(
                protection_cfg.get('critic_only_updates', 0)
            ),
            'reduced_lr_updates': int(
                protection_cfg.get('reduced_lr_updates', 0)
            ),
            'reduced_lr_scale': float(
                protection_cfg.get('reduced_lr_scale', 1.0)
            ),
        }
        if (
            self.actor_protection['enabled']
            and not (self.transfer_enabled or self.load_model)
        ):
            raise ValueError(
                'agent.actor_protection is reserved for transferred actors or '
                'a checkpoint resumed from a transferred run'
            )

        # Logging Configuration
        log_cfg = config_dict.get('logging', {})
        self.results_path = log_cfg.get('results_path', 'results/')
        self.results_path = self._ensure_seed_suffix(self.results_path)
        self.tb_file_name = log_cfg.get('tb_file_name', 'big_beamline_original')
        self.logger_file_name = log_cfg.get('logger_file_name', 'big_beamline_original.csv')
        self.save_model_file_name = log_cfg.get('save_model_file_name', '')
        self.constraint_diagnostics_path = log_cfg.get(
            'constraint_diagnostics_path',
            f'constraint_diagnostics_{self.seed}',
        )
        self.headers = tuple(log_cfg.get('headers', [
            'reward', 'initial_number_of_particles', 'number_of_particles',
            'done', 'itteration', 'current_element', 'dict_vars'
        ]))

        # Device configuration
        self.device = self._setup_device()

    def _ensure_seed_suffix(self, path_value: str) -> str:
        """Ensure directory-like path values are seed-specific."""
        normalized = str(path_value)
        has_trailing_slash = normalized.endswith(("/", "\\"))
        stripped = normalized.rstrip("/\\")
        if not stripped:
            stripped = "results"
        if not stripped.endswith(f"_{self.seed}"):
            stripped = f"{stripped}_{self.seed}"
        return f"{stripped}/" if has_trailing_slash else stripped

    def _substitute_seed_placeholders(self):
        """
        Recursively substitute {seed} placeholders in all configuration values.
        """
        def substitute_in_value(value):
            if isinstance(value, str):
                return value.replace("{seed}", str(self.seed))
            return value
        
        def substitute_in_dict(d):
            for key, value in d.items():
                if isinstance(value, dict):
                    substitute_in_dict(value)
                elif isinstance(value, str):
                    d[key] = substitute_in_value(value)
        
        substitute_in_dict(self._config)

    def _setup_device(self) -> torch.device:
        """Setup computation device based on availability"""
        if not self.cpu and torch.cuda.is_available():
            logger.info("Using CUDA GPU")
            return torch.device("cuda:0")
        elif not self.cpu and torch.backends.mps.is_available():
            logger.info("Using MPS (Metal Performance Shaders)")
            return torch.device("mps")
        else:
            logger.info("Using CPU")
            return torch.device("cpu")

    def setup_environment(self):
        """Setup and return the environment"""
        from rl_framework.Environment import ACCElegantEnvironment
        from rl_framework.Utils import setLogger

        environment_class = ACCElegantEnvironment
        environment_options = {}
        headers = self.headers
        append = self.load_model
        if self.constraint_spec.enabled:
            from lk6_v5.environment import ConstraintRegionEnvironment
            environment_class = ConstraintRegionEnvironment
            staged = self.lagrangian_config.get("staged") or {}
            sampling = staged.get("bunch_sampling") or {}
            if not isinstance(sampling, dict):
                raise ValueError("staged.bunch_sampling must be an object")
            environment_options = {
                'optimization_config': self.optimization_config,
                'constraint_log_dir': self.constraint_diagnostics_path,
                'constraint_run_id': self.experiment_id,
                'randomize_bunch_on_reset': sampling.get("randomize_on_reset", False),
            }
            log_path = Path(self.logger_file_name)
            append = self.load_model and log_path.exists() and log_path.stat().st_size > 0
            if append:
                # Resume with the old CSV's schema so rows never shift columns.
                with log_path.open(newline="") as stream:
                    headers = tuple(next(csv.reader(stream)))
            else:
                headers = tuple(dict.fromkeys(headers + environment_class.TERMINAL_LOG_FIELDS))
        logger_obj, file_handler = setLogger(append, self.logger_file_name, headers)

        env = environment_class(
            stage=self.stage,
            n_bins=self.n_bins,
            init_num_particles=self.init_num_particles,
            set_initial_particles=self.set_initial_particles,
            logger=logger_obj,
            file_handler=file_handler,
            reset_specific_keys_bool=self.reset_specific_keys_bool,
            reset_keys=self.reset_keys,
            validate_generated_lattice=self.validate_generated_lattice,
            input_beamline_file=self.input_beamline_file,
            beamline_name=self.beamline_name,
            output_beamline_file=self.output_beamline_file,
            input_beam_file=self.input_beam_file,
            elegant_input_filename=self.elegant_input_filename,
            elegant_path=self.elegant_path,
            sddsPath=self.sdds_path,
            override_dynamic_command=self.override_dynamic_command,
            overridden_command=self.overridden_command,
            results_path=self.results_path,
            seed=self.seed,
            **environment_options,
        )

        # Set max_steps dynamically from environment if not specified
        if self.max_steps is None:
            self.max_steps = env.max_num_of_vars

        return env, logger_obj, file_handler

    def setup_agent(self, env):
        """Setup and return the correct agent"""
        from rl_framework.Agents.DDPG import DDPGAgent

        if self.agent_type == "DDPG":
            if self.constraint_spec.enabled:
                raise ValueError(
                    "optimization.mode='lagrangian' requires "
                    "agent.agent_type='DDPGLagrangian'"
                )
            agent = DDPGAgent(
                env=env,
                alpha=self.alpha,
                beta=self.beta,
                batch_size=self.batch_size,
                gamma=self.gamma,
                tau=self.tau,
                max_size=self.max_size,
                noise_type=self.noise_type,
                log_interval=self.log_interval,
                eval_interval=self.eval_interval,
                seed=self.seed,
                exp=self.tb_file_name,
                load=self.load_model,
                load_tag=self.load_model_tag,
                convert=self.convert,
                experiment_id=self.experiment_id,
                experiment_title=self.experiment_title,
                actor_protection=self.actor_protection,
                replay_buffer_path=self.save_buffer_filepath,
            )
        elif self.agent_type == "DDPGLagrangian":
            if not self.constraint_spec.enabled:
                raise ValueError(
                    "DDPGLagrangian requires optimization.mode='lagrangian'"
                )
            from lk6_v5.rl import DDPGLagrangianAgent
            agent_class = DDPGLagrangianAgent
            if self.lagrangian_config.get("staged"):
                if self.transfer_enabled and self.lagrangian_config["staged"].get("reference_actor_settings_file"):
                    raise ValueError("Choose either historical weight transfer or reference settings initialization")
                from lk6_v5.staged import StagedLagrangianAgent
                agent_class = StagedLagrangianAgent
            agent = agent_class(
                env=env,
                alpha=self.alpha,
                beta=self.beta,
                batch_size=self.batch_size,
                gamma=self.gamma,
                tau=self.tau,
                max_size=self.max_size,
                noise_type=self.noise_type,
                log_interval=self.log_interval,
                eval_interval=self.eval_interval,
                seed=self.seed,
                exp=self.tb_file_name,
                load=self.load_model,
                load_tag=self.load_model_tag,
                convert=self.convert,
                experiment_id=self.experiment_id,
                experiment_title=self.experiment_title,
                actor_protection=self.actor_protection,
                replay_buffer_path=self.save_buffer_filepath,
                lagrangian_config=self.lagrangian_config,
            )
        else:
            raise ValueError(f"Unsupported agent type: {self.agent_type}")
        
        return agent

    def initialize_agent_for_experiment(self, agent):
        """Apply historical actor transfer or record the random baseline."""
        from rl_framework.actor_transfer import (
            record_random_initialization,
            transfer_actor_checkpoint,
        )

        initial_actor_path = os.path.join(
            agent.models_dir, 'ddpg_actor_initial.pth'
        )
        reference_file = getattr(agent, "reference_actor_settings_file", None)
        if reference_file is not None:
            path = Path(reference_file)
            report = dict(initialization="reference_initialized_actor", reference=str(path),
                          reference_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                          controllable_decisions=agent.env.constraint_layout.total_controllable_decisions)
            Path(initial_actor_path).parent.mkdir(parents=True, exist_ok=True)
            agent._atomic_torch_save(agent.actor.state_dict(), initial_actor_path)
            report_path = Path(self.transfer_report_path)
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(report, indent=2) + "\n")
        elif self.transfer_enabled:
            report = transfer_actor_checkpoint(
                self.transfer_actor_checkpoint,
                agent.actor,
                agent.actor_target,
                old_observation_size=self.transfer_old_observation_size,
                copy_action_indices=self.transfer_copy_action_indices,
                report_path=self.transfer_report_path,
                initial_actor_path=initial_actor_path,
            )
            if (
                self.agent_type == 'DDPGLagrangian'
                and self.transfer_reward_critic_checkpoint
            ):
                from lk6_v5.warm_start import transfer_reward_critic_checkpoint
                report['reward_critic_transfer'] = transfer_reward_critic_checkpoint(
                    self.transfer_reward_critic_checkpoint,
                    agent.critic,
                    agent.critic_target,
                    old_observation_size=self.transfer_old_observation_size,
                )
                # The actor-transfer helper already created the report; update
                # it atomically with the separately verified critic migration.
                report_path = Path(self.transfer_report_path)
                report_path.parent.mkdir(parents=True, exist_ok=True)
                report_path.write_text(
                    json.dumps(report, indent=2, sort_keys=True) + '\n'
                )
            logger.info(
                'Transferred historical actor for %s; equivalence error %.3e',
                self.experiment_id,
                report['max_abs_equivalence_error'],
            )
        else:
            report = record_random_initialization(
                agent.actor,
                agent.actor_target,
                report_path=self.transfer_report_path,
                initial_actor_path=initial_actor_path,
            )
            logger.info('Recorded random actor baseline for %s', self.experiment_id)
        return report

    def load_buffer(self, agent):
        """Load the requested replay buffer or fail with an actionable error."""
        if os.path.exists(self.load_buffer_filepath):
            agent.buffer.load(
                self.load_buffer_filepath,
                expected_obs_dim=agent.input_dims,
            )
            logger.info(f"Loaded replay buffer from {self.load_buffer_filepath}")
        else:
            raise FileNotFoundError(
                f"Requested replay buffer not found: {self.load_buffer_filepath}. "
                "Set `buffer.load_buffer_bool` to false to train from scratch."
            )

    def save_buffer(self, agent):
        """Save replay buffer"""
        agent.buffer.save(self.save_buffer_filepath)
        logger.info(f"Saved replay buffer to {self.save_buffer_filepath}")

    def load_agent_weights(self, agent, step: Optional[int] = None):
        """Load agent weights from checkpoints"""
        if self.load_model:
            if step:
                agent.load_models(step)
                logger.info(f"Loaded agent weights from step {step}")
            else:
                agent.load_models(tag=self.load_model_tag)
                logger.info(f"Loaded agent weights (tag={self.load_model_tag})")
        else:
            logger.info("Training from scratch (not loading pre-trained weights)")

    def train(self, agent, env):
        """Run training with the current configuration"""
        logger.info(
            "Training toward cumulative episode %s (currently at %s)...",
            self.n_episodes,
            agent.episodes,
        )
        
        scores = agent.train(
            n_episodes=self.n_episodes,
            max_steps=self.max_steps,
            greedy=self.greedy,
            greedy_end=self.greedy_end,
        )
        
        logger.info("Training completed")
        return scores

    def evaluate(self, agent, episodes: int = 1):
        """Evaluate the agent"""
        logger.info(f"Evaluating agent for {episodes} episode(s)...")
        agent.evaluate(episodes=episodes)
        logger.info("Evaluation completed")

    def __str__(self) -> str:
        """String representation of configuration"""
        config_str = "=" * 80 + "\n"
        config_str += "RL CONFIGURATION\n"
        config_str += "=" * 80 + "\n"
        config_str += f"  Agent Type: {self.agent_type}\n"
        config_str += f"  Experiment: {self.experiment_title} ({self.experiment_id})\n"
        config_str += f"  Device: {self.device}\n"
        config_str += f"  Training Episodes: {self.n_episodes}\n"
        config_str += (
            f"  Exploration Noise: {self.greedy} -> {self.greedy_end}\n"
        )
        config_str += f"  Max Steps per Episode: {self.max_steps}\n"
        config_str += f"  Learning Rates: Actor={self.alpha}, Critic={self.beta}\n"
        config_str += f"  Batch Size: {self.batch_size}\n"
        config_str += f"  Replay Buffer Size: {self.max_size}\n"
        config_str += f"  Discount Factor (γ): {self.gamma}\n"
        config_str += f"  Soft Update (τ): {self.tau}\n"
        config_str += f"  Initial Particles: {self.init_num_particles}\n"
        config_str += (
            f"  Reset Controls: {self.reset_keys if self.reset_specific_keys_bool else 'disabled'}\n"
        )
        config_str += f"  Results Path: {self.results_path}\n"
        config_str += f"  TensorBoard Log: {self.tb_file_name}\n"
        
        if self.transfer_enabled:
            config_str += (
                "  Initialization: historical actor transfer "
                f"({self.transfer_actor_checkpoint})\n"
            )
            if self.actor_protection['enabled']:
                config_str += (
                    "  Actor Protection: "
                    f"{self.actor_protection['critic_only_updates']} critic-only updates, "
                    f"then {self.actor_protection['reduced_lr_updates']} updates at "
                    f"{self.actor_protection['reduced_lr_scale']:.3g}x actor LR\n"
                )
            else:
                config_str += "  Actor Protection: disabled\n"
        elif self.load_model:
            config_str += f"  Load Model: True (warm start, tag={self.load_model_tag})\n"
        else:
            config_str += "  Initialization: random actor\n"
        
        if self.load_buffer_bool:
            config_str += f"  Load Buffer: True (from {self.load_buffer_filepath})\n"
        else:
            config_str += f"  Load Buffer: False (fresh buffer)\n"
        
        config_str += "=" * 80
        
        return config_str


def main():
    """Main training function"""
    # Parse command-line arguments
    args = parse_args()

    # Print environment info
    print_environment_info()

    try:
        # Load configuration file
        logger.info(f"Loading configuration from: {args.config}")
        config_dict = load_config(args.config)

        # Merge CLI arguments (they override config file)
        config_dict = merge_configs(config_dict, args)

        # Create RLConfig instance
        config = RLConfig(config_dict)

        resolved_setup = validate_runtime_config(
            config,
            Path(__file__).resolve().parent,
        )
        if args.check_setup:
            logger.info("RL-ABC setup check passed")
            for name, path in resolved_setup.items():
                logger.info("  %s: %s", name, path)
            for name, installed_version in dependency_versions().items():
                logger.info("  %s: %s", name, installed_version)
            return

        if args.mode == "evaluate" and not config.load_model:
            raise ValueError(
                "Evaluation mode requires `training.load_model: true` and a "
                "checkpoint in the seed-specific models directory."
            )

        # Set seed for reproducibility
        set_seed(config.seed)
        logger.info(f"Reproducibility seed set to: {config.seed}")

        # Print configuration
        logger.info(str(config))

        # Create results directory if it doesn't exist
        Path(config.results_path).mkdir(parents=True, exist_ok=True)

        # Setup environment
        logger.info("Setting up environment...")
        env, env_logger, file_handler = config.setup_environment()
        logger.info("Environment setup completed")

        # Setup agent
        logger.info("Setting up agent...")
        agent = config.setup_agent(env)
        logger.info("Agent setup completed")

        # Execute based on mode
        if args.mode == "train":
            if config.transfer_enabled or not config.load_model:
                config.initialize_agent_for_experiment(agent)

            # Load buffer if warm starting
            if config.load_buffer_bool:
                config.load_buffer(agent)

            # Load agent weights if warm starting
            if config.load_model:
                config.load_agent_weights(agent)

            # Train the agent
            scores = config.train(agent, env)

            # Save buffer for future training
            config.save_buffer(agent)

            # Evaluate after training
            config.evaluate(agent, episodes=1)

            logger.info("Training workflow completed successfully!")

        elif args.mode == "evaluate":
            if config.constraint_spec.enabled:
                agent.checkpoint_evaluation_only = True
            # Load pre-trained weights
            config.load_agent_weights(agent)

            # Evaluate the agent
            config.evaluate(agent, episodes=args.eval_episodes)

            logger.info("Evaluation completed successfully!")

    except (SetupError, FileNotFoundError) as e:
        logger.error("%s", e)
        sys.exit(2)
    except Exception as e:
        logger.error(f"Error during execution: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
