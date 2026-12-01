import os
import queue
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import sinais, telemetria
from app.main import app

CORPO_SCORE = {"markdown": "# Pessoa\n## RESUMO\nPython", "vaga": {"titulo": "Dev", "descricao": "Python", "keywords": [{"termo": "Python", "peso": 1}]}}


class PublicadorFalso:
    def __init__(self):
        self.sinais = []

    def enfileirar(self, sinal):
        self.sinais.append(sinal)


class SinaisTest(unittest.TestCase):
    def setUp(self):
        self.publicador = PublicadorFalso()
        patcher = patch("app.sinais._publicador", return_value=self.publicador)
        patcher.start()
        self.addCleanup(patcher.stop)

    @patch.dict(os.environ, {"DEMO_GRAFO": "1"})
    def test_rota_recebida_emite_sinal_http_com_a_correlacao(self):
        cabecalhos = {"x-correlacao-id": "corr-42", "x-prdal-origem": "worker"}

        resposta = TestClient(app).post("/score", json=CORPO_SCORE, headers=cabecalhos)

        self.assertEqual("corr-42", resposta.headers["x-correlacao-id"])
        sinal = self.publicador.sinais[-1]
        self.assertEqual(("worker", "ai-service:score", "http"), (sinal["origem"], sinal["destino"], sinal["tipo"]))
        self.assertEqual("corr-42", sinal["correlacaoId"])
        self.assertEqual(200, sinal["status"])

    @patch.dict(os.environ, {"DEMO_GRAFO": "1"})
    def test_sem_cabecalho_a_correlacao_vira_uuid(self):
        resposta = TestClient(app).post("/score", json=CORPO_SCORE)

        self.assertRegex(resposta.headers["x-correlacao-id"], r"^[0-9a-f-]{36}$")

    @patch.dict(os.environ, {"DEMO_GRAFO": "1"})
    def test_chamada_ao_modelo_emite_etapa_e_llm_com_tokens(self):
        atributos = {
            "prdal.chamador": "reescrita",
            "gen_ai.usage.input_tokens": 100,
            "gen_ai.usage.output_tokens": 20,
            "prdal.latencia_ms": 50,
        }

        telemetria.registrar_chamada(atributos, 0, 1)

        etapa, chamada = self.publicador.sinais[-2:]
        self.assertEqual(("ai-service", "ai-service:geracao", "interno"), (etapa["origem"], etapa["destino"], etapa["tipo"]))
        self.assertEqual(("ai-service:geracao", "llm", "llm"), (chamada["origem"], chamada["destino"], chamada["tipo"]))
        self.assertEqual(120, chamada["tokens"])

    @patch.dict(os.environ, {"DEMO_GRAFO": "0"})
    def test_desligado_nao_emite(self):
        TestClient(app).post("/score", json=CORPO_SCORE)

        self.assertEqual([], self.publicador.sinais)


class PublicadorTest(unittest.TestCase):
    def test_fila_cheia_descarta_o_sinal_sem_bloquear(self):
        publicador = sinais._Publicador.__new__(sinais._Publicador)
        publicador._fila = queue.Queue(maxsize=1)

        publicador.enfileirar({"id": "a"})
        publicador.enfileirar({"id": "b"})

        self.assertEqual({"id": "a"}, publicador._fila.get_nowait())
        self.assertTrue(publicador._fila.empty())
