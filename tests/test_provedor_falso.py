import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import llm, provedor_falso
from app.main import app
from tests.perfis import KEYWORDS_DEV, PERFIL_DEV, VAGA_DEV

TOOL_GERAR = {
    "name": "gerar_curriculo",
    "description": "Gera o curriculo da vaga",
    "input_schema": {"type": "object", "properties": {"vagaId": {"type": "string"}}, "required": ["vagaId"]},
}
SEM_MODELO_REAL = {"AI_PROVEDOR": "falso", "AI_MODEL": "", "ANTHROPIC_API_KEY": "", "ANTHROPIC_AUTH_TOKEN": ""}


def _texto(texto: str) -> dict:
    return {"role": "user", "content": [{"type": "text", "text": texto}]}


class ProvedorFalsoConfiguracaoTest(unittest.TestCase):
    def test_fora_de_desenvolvimento_o_servico_recusa_subir(self):
        with patch.dict(os.environ, {**SEM_MODELO_REAL, "PRDAL_AMBIENTE": "producao"}):

            with self.assertRaises(provedor_falso.ProvedorInvalido):
                llm.exigir_modelo_no_boot()

    def test_valor_desconhecido_recusa_subir(self):
        with patch.dict(os.environ, {"AI_PROVEDOR": "outro"}):

            with self.assertRaises(provedor_falso.ProvedorInvalido):
                llm.exigir_modelo_no_boot()

    def test_desligado_por_padrao(self):
        with patch.dict(os.environ, {"AI_PROVEDOR": ""}):

            ligado = provedor_falso.ligado()

        self.assertFalse(ligado)


@patch.dict(os.environ, SEM_MODELO_REAL)
class ProvedorFalsoRotasTest(unittest.TestCase):
    def setUp(self):
        self.cliente = TestClient(app)

    def test_ready_fica_pronto_sem_chave_nem_modelo(self):
        resposta = self.cliente.get("/ready")

        dependencias = {d["nome"]: d["estado"] for d in resposta.json()["dependencias"]}
        self.assertEqual("ok", dependencias["claude"])

    def test_turno_do_copiloto_pede_a_tool_citada(self):
        corpo = {"mensagens": [_texto("pode gerar o curriculo dessa vaga?")], "tools": [TOOL_GERAR]}

        resposta = self.cliente.post("/copiloto/turn", json=corpo)

        self.assertEqual(200, resposta.status_code)
        self.assertEqual("tool_use", resposta.json()["parada"])
        self.assertEqual("gerar_curriculo", resposta.json()["conteudo"][0]["name"])

    def test_analise_ats_responde_formato_valido(self):
        corpo = {"perfilMestre": PERFIL_DEV, "vaga": VAGA_DEV, "keywords": KEYWORDS_DEV}

        resposta = self.cliente.post("/analisar-ats", json=corpo)

        self.assertEqual(200, resposta.status_code, resposta.text)

    def test_geracao_devolve_markdown(self):
        corpo = {"perfilMestre": PERFIL_DEV, "vaga": VAGA_DEV, "keywords": KEYWORDS_DEV}

        resposta = self.cliente.post("/generate-cv", json=corpo)

        self.assertEqual(200, resposta.status_code, resposta.text)
        self.assertTrue(resposta.json()["markdown"].strip())

    def test_score_responde_formato_valido(self):
        corpo = {"markdown": "# Pessoa\n## RESUMO\nPython", "vaga": {**VAGA_DEV, "keywords": KEYWORDS_DEV}}

        resposta = self.cliente.post("/score", json=corpo)

        self.assertEqual(200, resposta.status_code, resposta.text)
