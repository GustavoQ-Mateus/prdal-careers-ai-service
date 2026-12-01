import hashlib
import json
import os
import re
import unicodedata
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

from pydantic import BaseModel

from .seguranca import em_desenvolvimento

VARIAVEL = "AI_PROVEDOR"
VALOR_FALSO = "falso"
MODELO_FALSO = "prdal-falso"
TOKENS_POR_PALAVRA = 1
TAMANHO_PEDACO_STREAM = 3
TEXTO_PADRAO = "Resposta determinística do provedor falso."
RESPOSTA_COPILOTO = "Entendi. Esta é uma resposta de teste do provedor falso, sem chamada ao modelo."
RESPOSTA_APOS_TOOL = "Pronto, executei a ação pedida. Resposta de teste do provedor falso."
PADRAO_FONTE = re.compile(r"^\[(?P<id>[^\]]+)\] (?P<natureza>factual|apoio) \| [^\n]*\n(?P<texto>[^\n]*)", re.MULTILINE)
PADRAO_EXPERIENCIA = re.compile(r"^- experienciaId=(?P<id>\S+) \|", re.MULTILINE)
PADRAO_CHAVE = re.compile(r"^- chave: (?P<chave>.+)$", re.MULTILINE)
KEYWORDS_FALSAS = (
    {"termo": "Python", "peso": 1.0, "tipo": "stack"},
    {"termo": "Docker", "peso": 0.8, "tipo": "ferramenta"},
    {"termo": "Scrum", "peso": 0.5, "tipo": "metodologia"},
)


class ProvedorInvalido(RuntimeError):
    pass


def provedor() -> str:
    return os.getenv(VARIAVEL, "").strip().lower()


def ligado() -> bool:
    return provedor() == VALOR_FALSO


def exigir_configuracao_valida() -> None:
    valor = provedor()
    if valor not in ("", VALOR_FALSO):
        raise ProvedorInvalido(f"{VARIAVEL}={valor} desconhecido; use vazio para o modelo real ou {VALOR_FALSO}")
    if valor == VALOR_FALSO and not em_desenvolvimento():
        raise ProvedorInvalido(f"{VARIAVEL}={VALOR_FALSO} so pode ligar com PRDAL_AMBIENTE=desenvolvimento")


def responder_estruturado(chamador: str, user: str, schema: type[BaseModel]) -> str:
    if chamador == "keywords":
        return json.dumps({"keywords": list(KEYWORDS_FALSAS)}, ensure_ascii=False)
    if chamador == "reescrita":
        return json.dumps(_reescrita(user), ensure_ascii=False)
    if chamador.startswith("juiz"):
        return json.dumps(_julgamento(user), ensure_ascii=False)
    return json.dumps(_instancia(schema.model_json_schema(), schema.model_json_schema(), "resposta"), ensure_ascii=False)


def _reescrita(user: str) -> dict[str, Any]:
    fontes = {achado["id"]: achado["texto"].strip() for achado in PADRAO_FONTE.finditer(user) if achado["natureza"] == "factual"}
    if PADRAO_CHAVE.search(user):
        reparos = [{"chave": achado["chave"].strip(), "texto": "", "fontes": []} for achado in PADRAO_CHAVE.finditer(user)]
        return {"titulo": {"texto": "", "fontes": []}, "resumo": [], "experiencias": [], "competencias": [], "reparos": reparos}
    primeira = next(iter(fontes.items()), None)
    titulo = {"texto": primeira[1], "fontes": [primeira[0]]} if primeira else {"texto": "", "fontes": []}
    experiencias = [
        {"experienciaId": achado["id"], "bullets": [{"texto": fontes[achado["id"]], "fontes": [achado["id"]]}]}
        for achado in PADRAO_EXPERIENCIA.finditer(user)
        if fontes.get(achado["id"])
    ]
    return {
        "titulo": titulo,
        "resumo": [titulo] if primeira else [],
        "experiencias": experiencias,
        "competencias": [],
        "reparos": [],
    }


def _julgamento(user: str) -> dict[str, Any]:
    notas = [
        {"chave": achado["chave"].strip(), "relacaoSustentada": True, "justificativa": "provedor falso"}
        for achado in PADRAO_CHAVE.finditer(user)
    ]
    return {"notas": notas}


def _instancia(schema: dict[str, Any], raiz: dict[str, Any], nome: str) -> Any:
    if "$ref" in schema:
        return _instancia(raiz["$defs"][schema["$ref"].rsplit("/", 1)[-1]], raiz, nome)
    for chave in ("anyOf", "oneOf", "allOf"):
        if chave in schema:
            opcoes = [opcao for opcao in schema[chave] if opcao.get("type") != "null"] or schema[chave]
            return _instancia(opcoes[0], raiz, nome)
    if "const" in schema:
        return schema["const"]
    if "enum" in schema:
        return schema["enum"][0]
    tipo = schema.get("type", "string")
    if tipo == "object":
        propriedades = schema.get("properties", {})
        return {
            campo: _instancia(schema_campo, raiz, campo)
            for campo, schema_campo in propriedades.items()
        }
    if tipo == "array":
        return [_instancia(schema.get("items", {}), raiz, nome) for _ in range(max(1, schema.get("minItems", 1)))]
    if tipo == "integer":
        return int(schema.get("minimum", 1))
    if tipo == "number":
        return float(schema.get("minimum", 1))
    if tipo == "boolean":
        return True
    return f"{TEXTO_PADRAO} ({nome})"


class _Stream:
    def __init__(self, resposta: SimpleNamespace) -> None:
        self._resposta = resposta
        self.current_message_snapshot = SimpleNamespace(usage=resposta.usage)

    def __enter__(self) -> "_Stream":
        return self

    def __exit__(self, *_: object) -> bool:
        return False

    def __iter__(self) -> Iterator[SimpleNamespace]:
        yield SimpleNamespace(type="message_start", message=self.current_message_snapshot)
        for bloco in self._resposta.content:
            yield SimpleNamespace(type="content_block_start", content_block=SimpleNamespace(type=bloco.type))
            if bloco.type != "text":
                continue
            palavras = bloco.text.split(" ")
            for inicio in range(0, len(palavras), TAMANHO_PEDACO_STREAM):
                pedaco = " ".join(palavras[inicio : inicio + TAMANHO_PEDACO_STREAM])
                yield SimpleNamespace(type="text", text=pedaco if inicio == 0 else " " + pedaco, snapshot="")

    def get_final_message(self) -> SimpleNamespace:
        return self._resposta


class _Mensagens:
    def create(self, **requisicao: Any) -> SimpleNamespace:
        return _responder_conversa(requisicao)

    def stream(self, **requisicao: Any) -> _Stream:
        return _Stream(_responder_conversa(requisicao))

    def count_tokens(self, **requisicao: Any) -> SimpleNamespace:
        return SimpleNamespace(input_tokens=_contar(requisicao))


class ClienteFalso:
    def __init__(self) -> None:
        self.messages = _Mensagens()

    def with_options(self, **_: Any) -> "ClienteFalso":
        return self


def _contar(conteudo: Any) -> int:
    return max(1, len(json.dumps(conteudo, ensure_ascii=False, default=str).split()) * TOKENS_POR_PALAVRA)


def _responder_conversa(requisicao: dict[str, Any]) -> SimpleNamespace:
    mensagens = requisicao.get("messages", [])
    ultima = mensagens[-1] if mensagens else {"content": []}
    tool = _tool_pedida(requisicao.get("tools", []), ultima)
    if tool is not None:
        bloco = SimpleNamespace(
            type="tool_use",
            id="toolu_falso_" + hashlib.sha256(json.dumps(mensagens, default=str).encode()).hexdigest()[:12],
            name=tool["name"],
            input=_instancia(tool.get("input_schema", {}), tool.get("input_schema", {}), tool["name"]),
        )
        return _resposta([bloco], "tool_use", requisicao)
    texto = RESPOSTA_APOS_TOOL if _veio_de_tool(ultima) else RESPOSTA_COPILOTO
    return _resposta([SimpleNamespace(type="text", text=texto)], "end_turn", requisicao)


def _resposta(blocos: list[SimpleNamespace], parada: str, requisicao: dict[str, Any]) -> SimpleNamespace:
    saida = sum(_contar(getattr(bloco, "text", None) or getattr(bloco, "input", {})) for bloco in blocos)
    return SimpleNamespace(
        model=MODELO_FALSO,
        stop_reason=parada,
        stop_details=None,
        content=blocos,
        usage=SimpleNamespace(
            input_tokens=_contar(requisicao.get("messages", [])),
            output_tokens=saida,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        ),
    )


def _blocos(mensagem: dict[str, Any]) -> list[dict[str, Any]]:
    conteudo = mensagem.get("content", [])
    if isinstance(conteudo, str):
        return [{"type": "text", "text": conteudo}]
    return [bloco if isinstance(bloco, dict) else vars(bloco) for bloco in conteudo]


def _veio_de_tool(mensagem: dict[str, Any]) -> bool:
    return any(bloco.get("type") == "tool_result" for bloco in _blocos(mensagem))


def _normalizar(texto: str) -> str:
    sem_acento = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", " ", sem_acento.lower())


def _tool_pedida(tools: list[dict[str, Any]], ultima: dict[str, Any]) -> dict[str, Any] | None:
    if not tools or _veio_de_tool(ultima):
        return None
    texto = " " + _normalizar(" ".join(str(bloco.get("text", "")) for bloco in _blocos(ultima))) + " "
    for tool in tools:
        partes = _normalizar(tool.get("name", "")).split()
        if partes and all(f" {parte}" in texto for parte in partes):
            return tool
    return None
