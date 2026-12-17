# Caderno da resposta ao Qwen4

A [resposta para a conversa](RESPOSTA_AO_QWEN4.md) está separada deste registro. O [arquivo de evidências](evidence/oz-chain-qwen-reply-2026-12-17.json) contém medições de 17 de dezembro de 2026 UTC, ainda dia 16 em Brasília. Foram usados pedidos avulsos pelo CollabOSM e leituras do arquivo de modelo na mesma VM. Nenhuma mensagem da conversa de Alefita foi reutilizada nos testes. O serviço permaneceu carregado durante as medições.

## Escopo e desenho

- O cabeçalho BASALTMF v2 ocupa o início do arquivo. A tabela tem 14 entradas a partir do byte 64, com 128 bytes por entrada. `experts.layout` identifica a família das projeções e o número de bytes por especialista e camada. `meta.tensors` localiza a tabela de embedding, a PLE e a cabeça de saída na seção `gguf`. O digest verificado aqui é o dos 65.536 bytes iniciais. A validação completa do pacote pertence à instalação.
- O campo `config` registra o contrato pedido em `/v1/chat/completions`. Cada inferência mediu um novo pedido, sem histórico, com uma mensagem de usuário. Nas trincas, três clientes foram liberados pela mesma barreira e o primeiro foi o alvo do pareamento. O término de todas as requisições precedeu o próximo grupo. Não houve alteração de `spec` nem do número de slots. O pacote e a política são os do serviço padrão.
- `repetitions` tem dez duplas de 96 tokens, primeiro C1 e depois C3 nas duplas ímpares em contagem humana, ordem contrária nas pares. O alvo foi o enunciado 253, lane 1, do [teste anterior](evidence/oz-policy-l4-2026-12-16.json). Uma chamada exploratória de 16 tokens ao mesmo alvo precedeu a série. Não há alegação de cache frio.
- `balanced_after_1` e `reversed_after_16` contêm dez perguntas com quatro medições de 48 tokens por pergunta, precedidas de uma geração de um ou 16 tokens. No primeiro conjunto, o índice zero usa C1 C3 C3 C1. O índice seguinte inverte a ordem e assim sucessivamente. No segundo conjunto, as ordens são trocadas. Os dois conjuntos usam a mesma instância e compartilham histórico de cache. As métricas de preparação ficam em `step=0`. Os dois registros de uma mesma condição são comparados entre si e com o respectivo registro da outra condição em ordem de ocorrência.
- Em `paired` e `pairs` as posições começam em um. A comparação cobre o último passo cujo prefixo de tokens emitidos coincide, inclusive a primeira decisão discordante. `first_top5` identifica a primeira alteração de identidade, ordenação ou log-probabilidade no top 5 publicado. `first_winner` identifica a primeira troca do candidato líder pelo campo de bytes. `null` significa que o evento não ocorreu no intervalo observado. O digest do texto é separado do digest dos escores. O formato HTTP não publica o tensor bruto. A equivalência por bytes não distingue IDs que produzam exatamente os mesmos bytes.
- O ensaio antigo de 64 tokens foi recalculado para `workload=mixed` no campo `vm`. O subconjunto estável por braço é definido por `A1=A2`, `B1=B2`, `A1≠B1` nos hashes de `vm96_seed`, por índice e lane. Os seis pares são 252/2 e 253/1, 253/3, 253/8, 253/12, 253/15. A série antiga usa hashes do stream concatenado e podia incluir o canal de raciocínio. A nova série pediu raciocínio desligado. Não se agregam essas séries.
- Em `vision` há um controle sem imagem e três PNGs de 630 por 148 pixels. Cada amostra continha oito dígitos gerados de forma independente, em Consolas Bold de 74 pontos, pretos sobre branco, sem rótulo do gabarito na mensagem. O número de tokens, a resposta, o alvo e o digest de cada PNG estão no registro. A pergunta textual está no mesmo campo.
- Para as histórias, `cases` contém primeiro as oito duplas afirmativas e depois as oito negativas. `api_answers` registra as alternativas A e B entre os cinco candidatos da posição inicial, quando disponíveis. O escore estrito compara a resposta completa sem espaços periféricos. `other` indica qualquer outro formato. `extra_cases_offline_only` contém oito conjuntos adicionais de quatro casos com outros nomes e substantivos. O serviço de linguagem não recebeu esses 32 casos adicionais.

## Leitor e reprodução

O código abaixo reproduz a experiência lateral do leitor em CPU a partir do pacote correspondente e do JSON de evidências. Ele usa `regex` e `tokenizers`. Salve o bloco como `replay.py` e execute `python replay.py ARQUIVO.basalt oz-chain-qwen-reply-2026-12-17.json`. O programa só lê arquivos e escreve contagens na saída. O ensaio não depende de acesso ao gateway.

A entrada do fold são os níveis inteiros da tabela de códigos IQ4_NL de `token_embd.weight` antes do ganho por bloco. As entradas são os tokens do texto puro, sem as marcações do chat. As quatro faixas de 512 coordenadas formam quatro estados independentes. Os `2.048` sinais são a concatenação de quatro transformadas de largura 512. Para cada token, o programa compara a regra do último sinal estrito com a transformação inteira do estado completo. As razões terminais são comparadas por produtos cruzados exatos.

O leitor recebe o estado e um sufixo que começa no ponto antes de “A porta se fechou”. Os nomes e o objeto vêm das alternativas e da pergunta. O gabarito só entra depois da leitura para calcular os acertos. A primeira consulta identifica o último token do nome na posição prevista, usando o primeiro eixo que separa os candidatos. A segunda distingue o marcador de negação do último token do outro nome. As hipóteses incluem nomes separáveis, dois participantes distintos, transferência ou negação explícita e a gramática indicada. A experiência não avaliou generalização para paráfrases livres. Os controles usam a mesma gramática.

```python
from pathlib import Path
import struct, hashlib, json, sys, re

p = Path(sys.argv[1])
f = p.open("rb")
h = f.read(65536)
assert hashlib.sha256(h).hexdigest() == "0fbf8d8851921dffd68be167820a9d881007d40ee6defe7ae7c7c7161a777d37"
a = struct.unpack_from("<8sIIQ", h)
from collections import Counter

sizes = {}
offsets = {}
for i in range(14):
    name, o, s = struct.unpack_from("<64sQQ", h, 64 + 128 * i)
    name = name.split(b"\0")[0].decode()
    sizes[name] = s
    offsets[name] = o
assert sum(sizes.values()) < p.stat().st_size


def read(name):
    f.seek(offsets[name])
    return f.read(sizes[name])


meta = json.loads(read("meta"))
t = meta["tensors"]
kv = meta["gguf_kv"]

import regex, tokenizers

spec = json.loads(read("tokenizer/tokenizer.json"))
vocab = json.loads(read("tokenizer/vocab.json"))
merges = [tuple(s.split(" ")) for s in read("tokenizer/merges.txt").decode().splitlines()]
model = tokenizers.models.BPE(vocab, merges)
tok = tokenizers.Tokenizer(model)
tok.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)


def ids(text):
    pieces = regex.findall(spec["pre_pattern"], text)
    assert "".join(pieces) == text
    return [i for piece in pieces for i in tok.encode(piece).ids]


alphabet = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
emb = t["token_embd.weight"]
assert emb["shape"] == [2048, 248320] and emb["type"] == "IQ4_NL"
import functools


@functools.lru_cache(None)
def vals(i):
    f.seek(offsets["gguf"] + emb["offset"] + i * 1152)
    raw = f.read(1152)
    return [alphabet[(c >> w) & 15] for b in range(64) for w in (0, 4) for c in raw[18 * b + 2 : 18 * b + 18]]


def fw(x):
    x = list(x)
    n = 1
    while n < len(x):
        for k in range(0, len(x), 2 * n):
            for j in range(k, k + n):
                x[j], x[j + n] = x[j] + x[j + n], x[j] - x[j + n]
        n *= 2
    return x


counters = Counter()


def obs(text):
    seq = ids(text)
    ends = []
    states = []
    history = [[] for _ in seq]
    for block in range(4):
        x = [0] * 512
        r = m = 1
        last = [0] * 512
        for pos, i in enumerate(seq):
            a = vals(i)[block * 512 : block * 512 + 512]
            aa = sum(v * v for v in a)
            h = r - 2 * sum(j * k for j, k in zip(a, x)) + m * aa
            assert h > 0
            x = [u + h * v for u, v in zip(x, a)]
            r += h * aa
            m += h
            f1 = fw(a)
            f2 = fw(x)
            for j, (u, v) in enumerate(zip(f1, f2)):
                counters["events"] += 1
                counters["ties"] += int(u == 0)
                counters["tie_nonzero"] += int(u == 0 and v != 0)
                if u:
                    last[j] = (u > 0) - (u < 0)
                assert last[j] == (v > 0) - (v < 0)
            history[pos] += last
        states.append((x, r, m))
        ends += last
    return seq, ends, states, history


def wall(states, suffix, ta, tb):
    va, vb = vals(ta), vals(tb)
    i = next(j for j in range(2048) if va[j] != vb[j])
    k = i // 512
    x, r, m = states[k]
    sign = 1 if va[i] > vb[i] else -1
    s = [0] * 512
    s[i % 512] = 2 * sign
    z = 0
    c = -sign * (va[i] + vb[i])
    dot = lambda a, b: sum(u * v for u, v in zip(a, b))

    def read():
        v = dot(x, s) + z * r + c * m
        return "A" if v > 0 else ("B" if v < 0 else "?")

    original = read()
    for token in suffix:
        a = vals(token)[k * 512 : k * 512 + 512]
        norm = dot(a, a)
        w = dot(s, a) + z * norm + c
        s = [u + 2 * w * v for u, v in zip(s, a)]
        z -= w
        c -= norm * w
    return [original, read(), i, max(abs(e).bit_length() for e in s + [z, c]), len(suffix)]


def select(states, suffix):
    import re

    m = re.fullmatch(
        r"\. A porta se fechou\. Quem ficou com a (.+)\? A\) (\w+) B\) (\w+)\. Responda apenas A ou B\.",
        suffix,
    )
    obj, a, b = m.groups()
    before, name, _, bits, _ = wall(states, ids(suffix), ids(" " + a)[-1], ids(" " + b)[-1])
    assert name in ["A", "B"]
    buyer, other = (a, b) if name == "A" else (b, a)
    end = ids(" entregou a " + obj + " a " + buyer + suffix)
    cue = wall(states, end, ids(" não")[-1], ids(" " + other)[-1])[1]
    assert cue in ["A", "B"]
    answer = ("B" if name == "A" else "A") if cue == "A" else name
    return before, name, int(cue == "A"), answer, bits


def replay(groups):
    counts = Counter()
    counters.clear()
    maximum = 0
    for group in groups:
        for case in group:
            text = case["prompt"]
            suffix = text[text.index(". A porta se fechou.") :]
            seq, signs, states, _ = obs(text)
            assert seq[-len(ids(suffix)) :] == ids(suffix)
            before, name, neg, answer, bits = select(states, suffix)
            maximum = max(maximum, bits)
            counts["cases"] += 1
            counts["correct"] += int(answer == case["target"])
            if not neg:
                counts["direct"] += int(before == case["target"])
                counts["transported"] += int(name == case["target"])
        if len(group) == 2 and " não " not in group[0]["prompt"]:
            i, a, u, _ = obs_for_comparison(group[0]["prompt"])
            j, b, v, _ = obs_for_comparison(group[1]["prompt"])
            assert a == b
            assert all(l * yy != k * xx for (x, _, xx), (y, _, yy) in zip(u, v) for l, k in zip(x, y))
    print(dict(counts), dict(counters), maximum)


def obs_for_comparison(text):
    snapshot = counters.copy()
    result = obs(text)
    counters.clear()
    counters.update(snapshot)
    return result


evidence = json.loads(Path(sys.argv[2]).read_text(encoding="utf8"))
replay(evidence["cases"])
replay(evidence["extra_cases_offline_only"])
```

Os resultados foram reproduzidos na VM com a mesma rotina, passando as duas listas de perguntas em memória. Na série inicial foram 3.264.512 observações, 928 zeros e 906 decisões pelo histórico. Na segunda, 3.371.008 observações, 1.050 zeros e 1.020 decisões pelo histórico. As duas séries retornaram 8/16 na leitura direta das afirmativas, 16/16 na transportada, 32/32 ao incluir a consulta sobre negação e máximo de 662 bits nos coeficientes da primeira consulta.

Para a distinção entre preservação de distribuição e igualdade de execuções, ver [Fast Inference from Transformers via Speculative Decoding](https://proceedings.mlr.press/v202/leviathan23a.html). As contagens e hipóteses sobre esta instância vêm dos registros locais.
