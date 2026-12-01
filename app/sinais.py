import json
import logging
import os
import queue
import threading
import uuid
from datetime import datetime, timezone
from typing import Any

import pika

EXCHANGE = "prdal.demo.sinais"
VALIDADE_MS = "10000"
CAPACIDADE_FILA = 1000
NO_CENTRAL = "ai-service"
NO_LLM = "llm"
HEADER_ORIGEM = "x-prdal-origem"
ORIGEM_PADRAO = "api"
ORIGENS_VALIDAS = frozenset({"api", "worker", "batch", "copiloto"})
SUBNO_POR_ROTA = (
    ("/copiloto", "copiloto"),
    ("/generate-cv", "geracao"),
    ("/geracao", "geracao"),
    ("/reduzir-curriculo", "geracao"),
    ("/analisar-ats", "analise-ats"),
    ("/score", "score"),
    ("/classify", "classificacao"),
    ("/keywords", "keywords"),
    ("/embeddings", "rag"),
    ("/rag", "rag"),
)
SUBNO_POR_CHAMADOR = {
    "reescrita": "geracao",
    "keywords": "keywords",
    "copiloto": "copiloto",
    "classificacao": "classificacao",
    "verificacao": "verificacao",
    "contexto": "rag",
}

logger = logging.getLogger("prdal.sinais")


def ligado() -> bool:
    return os.getenv("DEMO_GRAFO", "0").strip() == "1"


def subno_da_rota(rota: str) -> str | None:
    for prefixo, subno in SUBNO_POR_ROTA:
        if rota.startswith(prefixo):
            return f"{NO_CENTRAL}:{subno}"
    return None


def subno_do_chamador(chamador: str) -> str:
    if chamador.startswith("juiz"):
        return f"{NO_CENTRAL}:juiz"
    return f"{NO_CENTRAL}:{SUBNO_POR_CHAMADOR.get(chamador.split('.')[0], 'geracao')}"


def origem_de(recebida: str | None) -> str:
    valor = (recebida or "").strip()
    return valor if valor in ORIGENS_VALIDAS else ORIGEM_PADRAO


def emitir(origem: str, destino: str, tipo: str, correlacao_id: str | None, **campos: Any) -> None:
    if not ligado():
        return
    sinal = {
        "id": str(uuid.uuid4()),
        "ocorridoEm": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "correlacaoId": correlacao_id or "",
        "origem": origem,
        "destino": destino,
        "tipo": tipo,
        **{chave: valor for chave, valor in campos.items() if valor is not None},
    }
    _publicador().enfileirar(sinal)


class _Publicador:
    _canal: Any = None

    def __init__(self) -> None:
        self._fila: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=CAPACIDADE_FILA)
        threading.Thread(target=self._rodar, name="sinais-demo", daemon=True).start()

    def enfileirar(self, sinal: dict[str, Any]) -> None:
        try:
            self._fila.put_nowait(sinal)
        except queue.Full:
            return

    def _rodar(self) -> None:
        while True:
            sinal = self._fila.get()
            try:
                self._publicar(sinal)
            except Exception as exc:
                logger.warning("sinal descartado", extra={"causa": type(exc).__name__})
                self._canal = None

    def _publicar(self, sinal: dict[str, Any]) -> None:
        if self._canal is None or self._canal.is_closed:
            conexao = pika.BlockingConnection(pika.URLParameters(os.environ["RABBITMQ_URL"]))
            self._canal = conexao.channel()
        self._canal.basic_publish(
            exchange=EXCHANGE,
            routing_key="",
            body=json.dumps(sinal, ensure_ascii=False).encode(),
            properties=pika.BasicProperties(
                content_type="application/json",
                delivery_mode=pika.DeliveryMode.Transient,
                expiration=VALIDADE_MS,
                headers={
                    "mensagemId": sinal["id"],
                    "correlacaoId": sinal["correlacaoId"],
                    "ocorridoEm": sinal["ocorridoEm"],
                },
            ),
        )


_instancia: _Publicador | None = None
_trava = threading.Lock()


def _publicador() -> _Publicador:
    global _instancia
    with _trava:
        if _instancia is None:
            _instancia = _Publicador()
        return _instancia
