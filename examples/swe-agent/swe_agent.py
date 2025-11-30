import asyncio
import os
import shutil
import tempfile
from typing import Dict, Any

from transformers import PreTrainedTokenizerFast
from areal.api.workflow_api import RolloutWorkflow
from areal.experimental.openai import ArealOpenAI
from areal.api.cli_args import GenerationHyperparameters
from areal.utils import stats_tracker

from minisweagent import Model
from minisweagent.agents.default import DefaultAgent, AgentConfig
from minisweagent.environments.docker import DockerEnvironment, DockerEnvironmentConfig

@dataclass
class ArealModelConfig:
    model_name: str = "areal-policy"
    cost_per_input_token: float = 0.0
    cost_per_output_token: float = 0.0

class ArealMiniSWEModel(Model):
    def __init__(self, client: ArealOpenAI, config: ArealModelConfig = None):
        self.client = client
        self.config = config or ArealModelConfig()
        self.cost = 0.0
        self.n_calls = 0

    def query(self, messages: List[Dict[str, str]], **kwargs) -> Dict:
        response = self.client.chat.completions.create(
            messages=messages,
            **kwargs 
        )
        
        content = response.choices[0].message.content
        
        self.n_calls += 1
        
        return {
            "content": content,
            "role": "assistant",
        }

    def get_template_vars(self) -> Dict[str, Any]:
        return {
            "model_name": self.config.model_name,
            "model_cost": self.cost,
            "n_model_calls": self.n_calls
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
    ):
        self.gconfig = gconfig
        self.tokenizer = tokenizer
        self.dump_dir = dump_dir
        self.rollout_stat_scope = rollout_stat_scope
        self.n_trajs = n_trajs
        self.image_name = image_name
        self.timeout = timeout
        
        if self.dump_dir and not os.path.exists(self.dump_dir):
            os.makedirs(self.dump_dir, exist_ok=True)

    def _run_single_episode(self, client: ArealOpenAI, data: Dict[str, Any]):
        model = ArealMiniSWEModel(client=client)

        env_config = DockerEnvironmentConfig(
            image=self.image_name,
            timeout=30,
            container_timeout="10m",
        )
        env = DockerEnvironment(config_class=lambda **k: env_config)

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
        env.cleanup()
        return reward
      
    def _reward_fn(self, data: Dict[str, Any], env: DockerEnvironment) -> float:
      reward = 0.0
      # if output json is valid, reward 1.0, otherwise 0.0
      try:
          test_cmd = data.get("test_cmd", "")
          test_result = env.execute(test_cmd)
          if test_result['returncode'] == 0:
              reward = 1.0
          else:
              reward = 0.0
      except Exception:
          reward = 0.0
      return reward

    async def arun_episode(self, engine, data):
        clients = [
            ArealOpenAI(
                engine=engine, 
                tokenizer=self.tokenizer,
            )
            for _ in range(self.n_trajs)
        ]

        loop = asyncio.get_running_loop()
        tasks = [
            loop.run_in_executor(None, self._run_single_episode, clients[i], data)
            for i in range(self.n_trajs)
        ]

        rewards = await asyncio.gather(*tasks)

        for reward in rewards:
            stats_tracker.get(self.rollout_stat_scope).scalar(reward=reward)

        interactions_with_reward = {}
        for client in clients:
            client.apply_reward_discount(turn_discount=1.0)
            interactions = client.export_interactions(style="concat")
            interactions_with_reward.update(interactions)

        return interactions_with_reward