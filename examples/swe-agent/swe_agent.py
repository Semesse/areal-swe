import asyncio
import os
import tempfile
from dataclasses import dataclass
from typing import Any, Dict

from transformers import PreTrainedTokenizerFast

from areal.api.cli_args import GenerationHyperparameters
from areal.api.workflow_api import RolloutWorkflow
from areal.experimental.openai import ArealOpenAI
from areal.utils import stats_tracker

from minisweagent import Model
from minisweagent.agents.default import AgentConfig, DefaultAgent
from minisweagent.environments.local import LocalEnvironment, LocalEnvironmentConfig

@dataclass
class ArealModelConfig:
    model_name: str = "areal-policy"
    cost_per_input_token: float = 0.0
    cost_per_output_token: float = 0.0

class ArealMiniSWEModel(Model):
    def __init__(
        self,
        client: ArealOpenAI,
        config: ArealModelConfig | None = None,
        max_new_tokens: int | None = None,
    ):
        self.client = client
        self.config = config or ArealModelConfig()
        self.max_new_tokens = max_new_tokens
        self.cost = 0.0
        self.n_calls = 0

    def query(self, messages: list[dict[str, str]], **kwargs: Any) -> dict[str, Any]:
        async def _run() -> Any:
            max_completion_tokens = kwargs.get(
                "max_completion_tokens",
                self.max_new_tokens if self.max_new_tokens is not None else 256,
            )
            return await self.client.chat.completions.create(
                messages=messages,
                temperature=kwargs.get("temperature", 1.0),
                max_completion_tokens=max_completion_tokens,
                store=True,
            )

        response = asyncio.run(_run())

        content = response.choices[0].message.content
        self.n_calls += 1

        return {"content": content, "role": "assistant"}

    def get_template_vars(self) -> Dict[str, Any]:
        return {
            "model_name": self.config.model_name,
            "model_cost": self.cost,
            "n_model_calls": self.n_calls,
        }

class SWEAgentWorkflow(RolloutWorkflow):
    def __init__(
        self,
        gconfig: GenerationHyperparameters,
        tokenizer: PreTrainedTokenizerFast,
        image_name: str = "swe-agent/swe-agent:latest",
        dump_dir: str | None = None,
        rollout_stat_scope: str = "rollout",
        n_trajs: int = 1,
        timeout: int = 300,
        max_new_tokens: int | None = None,
    ):
        self.gconfig = gconfig
        self.tokenizer = tokenizer
        self.dump_dir = dump_dir
        self.rollout_stat_scope = rollout_stat_scope
        self.n_trajs = n_trajs
        self.image_name = image_name
        self.timeout = timeout
        # Prefer actor.max_new_tokens if provided; fall back to gconfig.max_new_tokens
        self.max_new_tokens = (
            max_new_tokens
            if max_new_tokens is not None
            else getattr(self.gconfig, "max_new_tokens", None)
        )

        if self.dump_dir and not os.path.exists(self.dump_dir):
            os.makedirs(self.dump_dir, exist_ok=True)

    def _run_single_episode(self, client: ArealOpenAI, data: Dict[str, Any]) -> float:
        model = ArealMiniSWEModel(client=client, max_new_tokens=self.max_new_tokens)

        temp_dir = tempfile.mkdtemp()
        env_config = LocalEnvironmentConfig(
            cwd=temp_dir,
            timeout=self.timeout,
        )
        env = LocalEnvironment(config_class=lambda **k: env_config)

        agent_config = AgentConfig(
            cost_limit=0,
            step_limit=8,
        )
        agent = DefaultAgent(model, env, config_class=lambda **k: agent_config)

        problem_statement = data.get("problem_statement", "")

        try:
            exit_status, result = agent.run(problem_statement)
        except Exception as e:
            exit_status = "ERROR"
            result = str(e)
        reward = self._reward_fn(data, env)
        client.set_final_reward(reward)
        os.rmdir(temp_dir)
        return reward
      
    def _reward_fn(self, data: Dict[str, Any], env: LocalEnvironment) -> float:
        reward = 0.0
        try:
            test_cmd = data.get("test_cmd", "")
            test_result = env.execute(test_cmd)
            return 1.0 if test_result["returncode"] == 0 else 0.0
        except Exception as e:
            return 0.0

    async def arun_episode(self, engine, data: dict[str, Any]):
        clients = [
            ArealOpenAI(
                engine=engine,
                tokenizer=self.tokenizer,
            )
            for _ in range(self.n_trajs)
        ]

        loop = asyncio.get_running_loop()
        tasks = [
            loop.run_in_executor(None, self._run_single_episode, client, data)
            for client in clients
        ]

        rewards = await asyncio.gather(*tasks)

        for reward in rewards:
            stats_tracker.get(self.rollout_stat_scope).scalar(reward=reward)

        interactions_with_reward: dict[str, Any] = {}
        for client in clients:
            client.apply_reward_discount(turn_discount=1.0)
            interactions = client.export_interactions(style="individual")
            interactions_with_reward.update(interactions)

        return interactions_with_reward