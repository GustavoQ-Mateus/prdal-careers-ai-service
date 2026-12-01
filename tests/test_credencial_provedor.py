import os
import unittest
from unittest.mock import patch

import anthropic

from app import llm

CHAVE = "chave-de-teste"


def _cabecalhos(env: dict[str, str]) -> dict[str, str]:
    with patch.dict(os.environ, env, clear=False):
        for nome in ("ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
            if nome not in env:
                os.environ.pop(nome, None)
        return anthropic.Anthropic(**llm.credencial_do_cliente()).auth_headers


class CredencialProvedorTest(unittest.TestCase):
    def test_openrouter_recebe_a_chave_como_bearer_sem_x_api_key(self):
        cabecalhos = _cabecalhos({"ANTHROPIC_BASE_URL": "https://openrouter.ai/api", "ANTHROPIC_API_KEY": CHAVE})

        self.assertEqual(f"Bearer {CHAVE}", cabecalhos.get("Authorization"))
        self.assertNotIn("X-Api-Key", cabecalhos)

    def test_anthropic_direto_mantem_x_api_key(self):
        cabecalhos = _cabecalhos({"ANTHROPIC_API_KEY": CHAVE})

        self.assertEqual(CHAVE, cabecalhos.get("X-Api-Key"))
        self.assertNotIn("Authorization", cabecalhos)

    def test_url_base_da_anthropic_mantem_x_api_key(self):
        cabecalhos = _cabecalhos({"ANTHROPIC_BASE_URL": "https://api.anthropic.com", "ANTHROPIC_API_KEY": CHAVE})

        self.assertEqual(CHAVE, cabecalhos.get("X-Api-Key"))

    def test_auth_token_explicito_tem_precedencia_com_terceiro(self):
        env = {"ANTHROPIC_BASE_URL": "https://openrouter.ai/api", "ANTHROPIC_AUTH_TOKEN": "token", "ANTHROPIC_API_KEY": CHAVE}

        cabecalhos = _cabecalhos(env)

        self.assertEqual("Bearer token", cabecalhos.get("Authorization"))
        self.assertNotIn("X-Api-Key", cabecalhos)
