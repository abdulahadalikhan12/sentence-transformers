# Fork-only branch: never part of a pull request.
"""Run documented workflows on tiny models; results that should agree are compared."""
import copy, itertools, os, random, shutil, sys, tempfile, traceback
import numpy as np, torch
from datasets import Dataset, DatasetDict
from sentence_transformers import (CrossEncoder, MultiVectorEncoder, SentenceTransformer, SparseEncoder,
    SentenceTransformerTrainer, SentenceTransformerTrainingArguments, util)

DENSE = "sentence-transformers-testing/stsb-bert-tiny-safetensors"
SPARSE = "sparse-encoder-testing/splade-bert-tiny-nq"
CROSS = "cross-encoder-testing/reranker-bert-tiny-gooaq-bce"
MULTI = "multi-vector-encoder-testing/bert-tiny-multi-vector"
W = "river engine paper cloud red walks quickly under seven old stones while music plays near the quiet harbour and children count bright yellow boats before rain".split()
rng = random.Random(1)
def sent(n=None): return " ".join(rng.choice(W) for _ in range(n or rng.randint(2, 40)))
TEXTS = [sent() for _ in range(37)]
RES = []
def check(name):
    def deco(f):
        try:
            r = f()
            RES.append(("OK " if r in (None, True) else "DIFF", name, "" if r in (None, True) else str(r)))
        except Exception as e:
            tb = traceback.extract_tb(e.__traceback__)[-1]
            RES.append(("EXC ", name, f"{type(e).__name__}: {str(e)[:400]} @ {tb.filename.split('site-packages/')[-1]}:{tb.lineno}"))
        print(*RES[-1], flush=True)
        return f
    return deco
def dn(x):
    if isinstance(x, torch.Tensor): return (x.to_dense() if x.is_sparse else x).detach().float().cpu()
    return torch.as_tensor(np.asarray(x)).float()
def same(a, b, tol=2e-5):
    if isinstance(a, list) or isinstance(b, list):
        if len(a) != len(b): return f"len {len(a)} vs {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            r = same(x, y, tol)
            if r is not None: return f"item {i}: {r}"
        return None
    a, b = dn(a), dn(b)
    if a.shape != b.shape: return f"shape {tuple(a.shape)} vs {tuple(b.shape)}"
    d = (a - b).abs().max().item() if a.numel() else 0
    return None if d < tol else f"max diff {d:.3g}"

def encode():
    for label, cls, name in (("dense", SentenceTransformer, DENSE), ("sparse", SparseEncoder, SPARSE), ("multi", MultiVectorEncoder, MULTI)):
        m = cls(name, device="cpu")
        for meth in ("encode", "encode_query", "encode_document"):
            enc = getattr(m, meth)
            ref = enc(TEXTS, batch_size=1)
            for bs in (3, 8, 64):
                check(f"{label}.{meth} batch {bs}")(lambda: same(ref, enc(TEXTS, batch_size=bs)))
            check(f"{label}.{meth} single")(lambda: same(ref[5], enc(TEXTS[5])))
            check(f"{label}.{meth} order")(lambda: same([ref[i] for i in range(36, -1, -1)], [x for x in enc(TEXTS[::-1])]))
            check(f"{label}.{meth} tensor")(lambda: same(ref, enc(TEXTS, convert_to_tensor=True)) if label != "multi" else None)
            check(f"{label}.{meth} chunked pool")(lambda: same(list(ref), list(enc(TEXTS, device=["cpu", "cpu"], chunk_size=5))))
            check(f"{label}.{meth} empty")(lambda: None if len(enc([])) == 0 else "nonempty")
        d = tempfile.mkdtemp(); m.save_pretrained(d); m2 = cls(d, device="cpu")
        check(f"{label} save/load")(lambda: same(list(m.encode(TEXTS)), list(m2.encode(TEXTS))))
        check(f"{label} half")(lambda: same(list(m.encode(TEXTS)), list(copy.deepcopy(m).bfloat16().encode(TEXTS)), 0.3))
        if label != "sparse":
            for td in (16, 64):
                a = m.encode(TEXTS, normalize_embeddings=True, truncate_dim=td)
                b = [torch.nn.functional.normalize(dn(x)[..., :td], dim=-1) for x in m.encode(TEXTS, normalize_embeddings=False)]
                check(f"{label} truncate {td}+normalize")(lambda: same(list(a), b))
                m3 = cls(name, device="cpu", truncate_dim=td); m3.save_pretrained(d + str(td))
                check(f"{label} truncate init {td}")(lambda: same(list(m3.encode(TEXTS)), list(m.encode(TEXTS, truncate_dim=td))))
                check(f"{label} truncate saved {td}")(lambda: same(list(cls(d + str(td), device="cpu").encode(TEXTS)), list(m3.encode(TEXTS))))
        else:
            for k in (1, 8, 50):
                full = dn(m.encode(TEXTS)); v, i = full.topk(k, dim=1); exp = torch.zeros_like(full).scatter(1, i, v)
                check(f"sparse max_active {k}")(lambda: same(exp, m.encode(TEXTS, max_active_dims=k)))
                check(f"sparse max_active pool {k}")(lambda: same(exp, m.encode(TEXTS, max_active_dims=k, device=["cpu", "cpu"])))
            check("sparse decode")(lambda: None if len(m.decode(m.encode(TEXTS), top_k=5)) == 37 else "len")
        for prec in ("int8", "uint8", "binary", "ubinary"):
            if label == "dense":
                f = m.encode(TEXTS)
                check(f"dense precision {prec}")(lambda: same(m.encode(TEXTS, precision=prec), util.quantize_embeddings(f, prec)))
    from sentence_transformers.sentence_transformer.modules import Pooling
    m = SentenceTransformer(DENSE, device="cpu"); tok = m.tokenizer
    for mode in ("cls", "max", "mean", "mean_sqrt_len_tokens", "weightedmean", "lasttoken"):
        def go():
            p = Pooling(8, pooling_mode=mode); x = torch.randn(4, 6, 8); L = [1, 3, 6, 4]
            r = {}
            for side in ("right", "left"):
                e = torch.randn(4, 6, 8); a = torch.zeros(4, 6, dtype=torch.long)
                for i, n in enumerate(L):
                    s = slice(0, n) if side == "right" else slice(6 - n, 6); e[i, s] = x[i, :n]; a[i, s] = 1
                r[side] = p({"token_embeddings": e, "attention_mask": a})["sentence_embedding"]
            return same(r["right"], r["left"])
        check(f"pooling {mode} padding side")(go)
    ce = CrossEncoder(CROSS, device="cpu"); pairs = [(a, b) for a, b in zip(TEXTS, TEXTS[::-1])]
    ref = ce.predict(pairs, batch_size=1)
    for bs in (4, 64): check(f"cross batch {bs}")(lambda: same(ref, ce.predict(pairs, batch_size=bs)))
    check("cross pool")(lambda: same(ref, ce.predict(pairs, device=["cpu", "cpu"], chunk_size=4)))
    check("cross rank")(lambda: same([ce.predict([(TEXTS[0], t) for t in TEXTS])[h["corpus_id"]] for h in ce.rank(TEXTS[0], TEXTS)], [h["score"] for h in ce.rank(TEXTS[0], TEXTS)]))
    d = tempfile.mkdtemp(); ce.save_pretrained(d); check("cross save/load")(lambda: same(ref, CrossEncoder(d, device="cpu").predict(pairs)))

def search():
    g = torch.Generator().manual_seed(0); C = torch.randn(300, 32, generator=g); Q = torch.randn(23, 32, generator=g)
    from sentence_transformers.util import cos_sim, dot_score, euclidean_sim, manhattan_sim, semantic_search
    from sentence_transformers.util.quantization import semantic_search_faiss, semantic_search_usearch
    for fn in (cos_sim, dot_score, euclidean_sim, manhattan_sim):
        S = fn(Q, C); v, i = S.topk(7)
        for qc, cc in ((100, 500000), (4, 13), (1, 3)):
            def go():
                r = semantic_search(Q, C, query_chunk_size=qc, corpus_chunk_size=cc, top_k=7, score_function=fn)
                return None if [[h["corpus_id"] for h in x] for x in r] == i.tolist() else "ids"
            check(f"semantic_search {fn.__name__} {qc},{cc}")(go)
    Cn, Qn = torch.nn.functional.normalize(C).numpy(), torch.nn.functional.normalize(Q).numpy()
    ex = (Qn @ Cn.T).argsort(1)[:, ::-1][:, :10]
    for nm, f, precs in (("faiss", semantic_search_faiss, ("float32", "uint8", "ubinary")), ("usearch", semantic_search_usearch, ("float32", "int8", "ubinary", "binary"))):
        for p in precs:
            for given in (False, True):
                def go():
                    cal = Cn; cq = util.quantize_embeddings(Cn, p, calibration_embeddings=cal); kw = dict(calibration_embeddings=cal, corpus_precision=p, top_k=10, rescore=p != "float32", rescore_multiplier=8, exact=True)
                    if given:
                        idx = f(Qn, cq, output_index=True, **kw)[2]; r = f(Qn, corpus_index=idx, **kw)[0]
                    else: r = f(Qn, cq, **kw)[0]
                    rec = np.mean([len({h["corpus_id"] for h in x} & set(e)) / 10 for x, e in zip(r, ex)]); mono = all([h["score"] for h in x] == sorted([h["score"] for h in x], reverse=True) for x in r)
                    print(f"   recall {nm} {p} given={given}: {rec:.3f} descending={mono}"); return None if rec > .75 and (mono or p == "float32") else f"recall {rec:.3f} mono {mono}"
                check(f"{nm} {p} given_index={given}")(go)
    m = SentenceTransformer(DENSE, device="cpu"); docs = [sent(rng.randint(4, 14)) for _ in range(120)]; qs = [sent(5) for _ in range(30)]
    base = {"query": qs + qs[:6], "answer": docs[:36]}
    ds = Dataset.from_dict(base)
    qe, de = m.encode_query(qs, normalize_embeddings=True), m.encode_document(docs, normalize_embeddings=True)
    pos = {}
    for q, a in zip(base["query"], base["answer"]): pos.setdefault(q, set()).add(a)
    exp = {q: [docs[j] for j in (-qe[k] @ de.T).argsort() if docs[j] not in pos[q]][:3] for k, q in enumerate(qs)}
    for faiss, fmt, sf in itertools.product((False, True), ("triplet", "n-tuple", "labeled-pair", "labeled-list"), (False, True)):
        def go():
            r = util.mine_hard_negatives(ds, m, corpus=docs, num_negatives=3, output_format=fmt, use_faiss=faiss, output_scores=sf, verbose=False)
            got = {}
            for row in r:
                q = row["query"]
                if fmt == "triplet": n = [row["negative"]]
                elif fmt == "n-tuple": n = [row[f"negative_{i}"] for i in (1, 2, 3)]
                elif fmt == "labeled-list": n = [x for x in row["answer"] if x not in pos[q]]
                else: n = [] if row["answer"] in pos[q] else [row["answer"]]
                got.setdefault(q, set()).update(n)
            bad = [q for q in qs if got.get(q) != set(exp[q])]
            return f"{len(bad)} queries differ" if bad else None
        check(f"mine faiss={faiss} {fmt} scores={sf}")(go)
    from sentence_transformers.sentence_transformer.evaluation import InformationRetrievalEvaluator, RerankingEvaluator, ParaphraseMiningEvaluator
    from sentence_transformers.sparse_encoder.evaluation import SparseInformationRetrievalEvaluator, SparseRerankingEvaluator
    from sentence_transformers.multi_vector_encoder.evaluation import MultiVectorInformationRetrievalEvaluator, MultiVectorRerankingEvaluator
    r2 = random.Random(3); Qd = {f"q{i}": q for i, q in enumerate(qs)}; Cd = {f"d{i}": x for i, x in enumerate(docs)}
    rel = {q: set(r2.sample(list(Cd), r2.randint(1, 15))) for q in Qd}
    def brute(sc):
        S = torch.as_tensor(sc); o = {}
        ks = (1, 3, 5, 10); acc = {k: [] for k in ks}; P = {k: [] for k in ks}; R = {k: [] for k in ks}; mrr = []; nd = []; ap = []
        for i, q in enumerate(Qd):
            order = [f"d{j}" for j in S[i].argsort(descending=True, stable=True).tolist()]; h = [x in rel[q] for x in order]; n = len(rel[q])
            for k in ks: acc[k].append(any(h[:k])); P[k].append(sum(h[:k]) / k); R[k].append(sum(h[:k]) / n)
            mrr.append(next((1 / (j + 1) for j in range(10) if h[j]), 0)); nd.append(sum(x / np.log2(j + 2) for j, x in enumerate(h[:10])) / sum(1 / np.log2(j + 2) for j in range(min(10, n))))
            c = 0; s = 0
            for j, x in enumerate(h[:100]):
                if x: c += 1; s += c / (j + 1)
            ap.append(s / min(100, n))
        for k in ks: o[f"accuracy@{k}"] = np.mean(acc[k]); o[f"precision@{k}"] = np.mean(P[k]); o[f"recall@{k}"] = np.mean(R[k])
        o["mrr@10"] = np.mean(mrr); o["ndcg@10"] = np.mean(nd); o["map@100"] = np.mean(ap); return o
    for label, model, E in (("dense", m, InformationRetrievalEvaluator), ("sparse", SparseEncoder(SPARSE, device="cpu"), SparseInformationRetrievalEvaluator), ("multi", MultiVectorEncoder(MULTI, device="cpu"), MultiVectorInformationRetrievalEvaluator)):
        def scores(): return dn(model.similarity(model.encode_query(qs), model.encode_document(docs)))
        for cc in (50000, 17):
            def go():
                r = E(Qd, Cd, rel, corpus_chunk_size=cc, write_csv=False)(model); b = brute(scores()); bad = []
                for k, v in b.items():
                    hit = [x for x in r if x.endswith(k) and (len([y for y in r if y.endswith(k)]) == 1 or model.similarity_fn_name in x)]
                    if not hit: bad.append(f"missing {k}")
                    elif abs(float(r[hit[0]]) - v) > 1e-6: bad.append(f"{hit[0]} {r[hit[0]]:.4f} vs {v:.4f}")
                return "; ".join(bad) or None
            check(f"IR evaluator {label} chunk {cc}")(go)
    samples = [{"query": Qd[q], "positive": [Cd[x] for x in rel[q]], "negative": [Cd[x] for x in Cd if x not in rel[q]]} for q in Qd]
    for label, model, E in (("dense", m, RerankingEvaluator), ("sparse", SparseEncoder(SPARSE, device="cpu"), SparseRerankingEvaluator), ("multi", MultiVectorEncoder(MULTI, device="cpu"), MultiVectorRerankingEvaluator)):
        def go():
            a, b = [E(samples, write_csv=False, use_batched_encoding=u)(model) for u in (True, False)]; bf = brute(dn(model.similarity(model.encode_query(qs), model.encode_document(docs))))
            bad = [f"{k} {a[k]} vs {b[k]}" for k in a if abs(a[k] - b[k]) > 1e-6]; print("  ", a, bf["mrr@10"], bf["ndcg@10"]); return bad or None
        check(f"rerank evaluator {label}")(go)

def losses():
    from sentence_transformers.sentence_transformer import losses as L
    from sentence_transformers.sparse_encoder import losses as SL
    from sentence_transformers.multi_vector_encoder import losses as ML
    from sentence_transformers.cross_encoder import losses as CL
    def feats(m, cols): return [m.preprocess(c) if hasattr(m, "preprocess") else m.tokenize(c) for c in cols]
    def grad(m, loss, cols, labels=None, raw=False):
        m.zero_grad(); m.eval(); f = cols if raw else feats(m, cols); v = loss(f, labels)
        if isinstance(v, dict): v = sum(v.values())
        v.backward(); return v.detach(), [p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in m.parameters()]
    def cmp(m, a, b, cols, labels=None, raw=False, tol=1e-4):
        va, ga = grad(m, a, cols, labels, raw); vb, gb = grad(m, b, cols, labels, raw)
        if abs(va - vb) > tol: return f"loss {va} vs {vb}"
        n = torch.sqrt(sum((x - y).pow(2).sum() for x, y in zip(ga, gb))) / (torch.sqrt(sum(x.pow(2).sum() for x in ga)) + 1e-9)
        return None if n < 1e-3 else f"rel grad diff {n:.3g}"
    cols3 = [[sent(6) for _ in range(11)] for _ in range(3)]; cols2 = cols3[:2]; cols4 = cols3 + [[sent(9) for _ in range(11)]]
    m = SentenceTransformer(DENSE, device="cpu"); guide = SentenceTransformer(DENSE, device="cpu")
    for nm, c in (("pairs", cols2), ("triplets", cols3), ("2neg", cols4)):
        for mb in (1, 4, 32):
            check(f"CMNRL {nm} mb{mb}")(lambda: cmp(m, L.MultipleNegativesRankingLoss(m), L.CachedMultipleNegativesRankingLoss(m, mini_batch_size=mb), c))
            check(f"CMNRL tokens {nm} mb{mb}")(lambda: cmp(m, L.MultipleNegativesRankingLoss(m), L.CachedMultipleNegativesRankingLoss(m, mini_batch_num_tokens=40), c))
            check(f"CMNSRL {nm} mb{mb}")(lambda: cmp(m, L.MultipleNegativesSymmetricRankingLoss(m), L.CachedMultipleNegativesSymmetricRankingLoss(m, mini_batch_size=mb), c))
            check(f"CGIST {nm} mb{mb}")(lambda: cmp(m, L.GISTEmbedLoss(m, guide), L.CachedGISTEmbedLoss(m, guide, mini_batch_size=mb), c) if len(c) < 4 else None)
        for part, hm in itertools.product(("joint", "per_direction"), (None, "in_batch_negatives", "hard_negatives", "all_negatives")):
            if hm == "hard_negatives" and len(c) == 2: continue
            kw = dict(directions=("query_to_doc", "query_to_query", "doc_to_query", "doc_to_doc"), partition_mode=part, hardness_mode=hm, hardness_strength=5.0 if hm else 0.0)
            check(f"CMNRL {nm} {part} {hm}")(lambda: cmp(m, L.MultipleNegativesRankingLoss(m, **kw), L.CachedMultipleNegativesRankingLoss(m, mini_batch_size=4, **kw), c, tol=1e-3))
        for M in (dict(matryoshka_dims=[128, 64, 16]), dict(matryoshka_dims=[128, 64, 16], matryoshka_weights=[1, .5, 2])):
            check(f"Matryoshka cached {nm} {list(M)[-1]}")(lambda: cmp(m, L.MatryoshkaLoss(m, L.MultipleNegativesRankingLoss(m), **M), L.MatryoshkaLoss(m, L.CachedMultipleNegativesRankingLoss(m, mini_batch_size=4), **M), c, tol=1e-3))
            def go():
                e = [m(f)["sentence_embedding"].detach() for f in feats(m.eval(), c)]; b = L.MultipleNegativesRankingLoss(m); w = M.get("matryoshka_weights", [1, 1, 1])
                exp = sum(float(b.compute_loss_from_embeddings([x[:, :d] for x in e], None)) * k for d, k in zip(M["matryoshka_dims"], w)); v = float(L.MatryoshkaLoss(m, b, **M)(feats(m, c), None)); return None if abs(v - exp) < 1e-3 else f"{v} vs {exp}"
            check(f"Matryoshka value {nm}")(go)
    s = SparseEncoder(SPARSE, device="cpu")
    for nm, c in (("pairs", cols2), ("triplets", cols3), ("2neg", cols4)):
        for mb, q, only in itertools.product((3, 32), (None, 1e-2), (False, True)):
            if only and q: continue
            kw = dict(document_regularizer_weight=1e-2, query_regularizer_weight=q, use_document_regularizer_only=only)
            check(f"CachedSplade {nm} mb{mb} q={q} only={only}")(lambda: cmp(s, SL.SpladeLoss(s, SL.SparseMultipleNegativesRankingLoss(s), **kw), SL.CachedSpladeLoss(s, SL.SparseMultipleNegativesRankingLoss(s), mini_batch_size=mb, **kw), c, tol=1e-2))
    v = MultiVectorEncoder(MULTI, device="cpu")
    for nm, c in (("pairs", cols2), ("triplets", cols3)):
        for mb, sm in itertools.product((3, 32), (None, 2)):
            check(f"MV cached {nm} mb{mb} s{sm}")(lambda: cmp(v, ML.MultiVectorMultipleNegativesRankingLoss(v), ML.CachedMultiVectorMultipleNegativesRankingLoss(v, mini_batch_size=mb, score_mini_batch_size=sm), c, tol=1e-3))
    ce = CrossEncoder(CROSS, device="cpu")
    for nm, c in (("pairs", cols2), ("triplets", cols3)):
        for mb in (3, 32):
            check(f"CE cached MNRL {nm} mb{mb}")(lambda: cmp(ce, CL.MultipleNegativesRankingLoss(ce, num_negatives=None), CL.CachedMultipleNegativesRankingLoss(ce, num_negatives=None, mini_batch_size=mb), c, raw=True, tol=1e-3))
    ql = [sent(4) for _ in range(5)]; dl = [[sent(6) for _ in range(n)] for n in (1, 3, 5, 2, 4)]; yl = [torch.tensor([float(rng.randint(0, 3)) for _ in d]) for d in dl]
    for LN in ("LambdaLoss", "ListNetLoss", "ListMLELoss", "PListMLELoss", "RankNetLoss", "ADRMSELoss"):
        if not hasattr(CL, LN): continue
        check(f"CE {LN} minibatch")(lambda: cmp(ce, getattr(CL, LN)(ce), getattr(CL, LN)(ce, mini_batch_size=3), [ql, dl], yl, raw=True, tol=1e-3))
        def perm():
            o = [4, 2, 0, 3, 1]; a = grad(ce, getattr(CL, LN)(ce), [ql, dl], yl, True)[0]; b = grad(ce, getattr(CL, LN)(ce), [[ql[i] for i in o], [dl[i] for i in o]], [yl[i] for i in o], True)[0]; return None if abs(a - b) < 1e-3 else f"{a} vs {b}"
        check(f"CE {LN} query order")(perm)

def train():
    from sentence_transformers.sentence_transformer import losses as L
    def model():
        torch.manual_seed(0); m = SentenceTransformer(DENSE, device="cpu")
        for x in m.modules():
            if isinstance(x, torch.nn.Dropout): x.p = 0.0
        return m
    p = Dataset.from_dict({"anchor": [sent(5) for _ in range(40)], "positive": [sent(5) for _ in range(40)]})
    q = Dataset.from_dict({"sentence1": [sent(5) for _ in range(24)], "sentence2": [sent(5) for _ in range(24)], "score": [rng.random() for _ in range(24)]})
    lab = Dataset.from_dict({"sentence": [sent(5) for _ in range(40)], "label": [i % 4 for i in range(40)]})
    def run(data, lossf, resume=None, ev=False, **kw):
        m = model(); seen = []; out = tempfile.mkdtemp()
        a = dict(output_dir=out, num_train_epochs=2, per_device_train_batch_size=8, learning_rate=1e-3, report_to="none", save_strategy="no", logging_strategy="no", use_cpu=True, seed=7, warmup_steps=2); a.update(kw)
        if ev: a.update(eval_strategy="steps", eval_steps=1)
        t = SentenceTransformerTrainer(model=m, args=SentenceTransformerTrainingArguments(**a), train_dataset=data, eval_dataset=data if ev else None, loss=lossf(m)); t.train(resume_from_checkpoint=resume)
        return m, out, t
    W0 = lambda m: torch.cat([x.detach().flatten() for x in m.parameters()])
    mn = lambda m: L.MultipleNegativesRankingLoss(m); multi = lambda m: {"p": L.MultipleNegativesRankingLoss(m), "q": L.CoSENTLoss(m)}
    cases = {"single": (p, mn, {}), "nodup": (p, mn, dict(batch_sampler="no_duplicates")), "nodup_hash": (p, mn, dict(batch_sampler="no_duplicates_hashed")),
        "group": (lab, lambda m: L.BatchAllTripletLoss(m), dict(batch_sampler="group_by_label")), "multi_prop": (DatasetDict(p=p, q=q), multi, {}), "multi_rr": (DatasetDict(p=p, q=q), multi, dict(multi_dataset_batch_sampler="round_robin")),
        "accum": (p, mn, dict(gradient_accumulation_steps=2)), "accum_multi": (DatasetDict(p=p, q=q), multi, dict(gradient_accumulation_steps=2)), "workers": (DatasetDict(p=p, q=q), multi, dict(dataloader_num_workers=2)),
        "iter": (p.to_iterable_dataset(), mn, dict(max_steps=9)), "prompts": (p, mn, dict(prompts={"anchor": "query: ", "positive": "passage: "})), "streamed_len": (p, mn, dict(train_sampling_strategy="sequential"))}
    for nm, (d, lf, kw) in cases.items():
        try: ref, _, t0 = run(d, lf, **kw); tot = t0.state.global_step
        except Exception as e: RES.append(("EXC ", nm, repr(e)[:300])); print(*RES[-1], flush=True); continue
        print(nm, "steps", tot)
        check(f"{nm} repeat")(lambda: same(W0(ref), W0(run(d, lf, **kw)[0])))
        check(f"{nm} eval on/off")(lambda: same(W0(ref), W0(run(d, lf, ev=nm != "iter", **kw)[0])))
        for st in sorted({2, max(1, tot // 2), max(1, tot - 1)}):
            def go():
                _, out, _ = run(d, lf, **{**kw, "save_strategy": "steps", "save_steps": st, "save_total_limit": None}); r, _, _ = run(d, lf, resume=os.path.join(out, f"checkpoint-{st}"), **kw); return same(W0(ref), W0(r), 1e-4)
            check(f"{nm} resume at {st}/{tot}")(go)
        def best():
            _, out, t = run(d, lf, ev=True, **{**kw, "save_strategy": "steps", "save_steps": 1, "load_best_model_at_end": True}); b = SentenceTransformer(t.state.best_model_checkpoint, device="cpu"); return same(W0(t.model), W0(b), 1e-6)
        if nm in ("single", "multi_prop"): check(f"{nm} best model")(best)
def extra():
    from sentence_transformers.sparse_encoder import losses as SL
    from sentence_transformers.sentence_transformer import losses as L
    from sentence_transformers.base.modules import Router
    from sentence_transformers.sentence_transformer.modules import Pooling, Transformer, StaticEmbedding, Normalize
    def nodrop(m):
        m.train()
        for x in m.modules():
            if isinstance(x, torch.nn.Dropout): x.p = 0.0
        return m
    def grad(m, loss, cols):
        m.zero_grad(); f = [m.preprocess(c) for c in cols]; v = loss(f, None); v = sum(v.values()) if isinstance(v, dict) else v; v.backward()
        return float(v), torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten() for p in m.parameters()]).clone()
    s = nodrop(SparseEncoder(SPARSE, device="cpu")); c3 = [[sent(6) for _ in range(11)] for _ in range(4)]
    for n, mb, q, only in itertools.product((2, 3, 4), (3, 32), (None, 1e-2), (False, True)):
        if only and q: continue
        def go():
            kw = dict(document_regularizer_weight=1e-2, query_regularizer_weight=q, use_document_regularizer_only=only)
            a = grad(s, SL.SpladeLoss(s, SL.SparseMultipleNegativesRankingLoss(s), **kw), c3[:n]); b = grad(s, SL.CachedSpladeLoss(s, SL.SparseMultipleNegativesRankingLoss(s), mini_batch_size=mb, **kw), c3[:n])
            r = float((a[1] - b[1]).norm() / a[1].norm()); return None if abs(a[0] - b[0]) < 1e-2 and r < 1e-3 else f"loss {a[0]} {b[0]} grad {r:.3g}"
        check(f"CachedSplade cols{n} mb{mb} q={q} only={only}")(go)
    ref = SentenceTransformer(DENSE, device="cpu")
    def tr(): return Transformer(DENSE)
    t = tr(); router = SentenceTransformer(modules=[Router.for_query_document([t, Pooling(t.get_embedding_dimension(), "mean")], [StaticEmbedding(ref.tokenizer, embedding_dim=128)]), Normalize()], device="cpu")
    d = tempfile.mkdtemp(); router.save_pretrained(d); r2 = SentenceTransformer(d, device="cpu")
    for meth in ("encode", "encode_query", "encode_document"):
        a = getattr(router, meth)(TEXTS, batch_size=1)
        check(f"router {meth} batch")(lambda: same(a, getattr(router, meth)(TEXTS, batch_size=16)))
        check(f"router {meth} saved")(lambda: same(a, getattr(r2, meth)(TEXTS)))
        check(f"router {meth} pool")(lambda: same(a, getattr(router, meth)(TEXTS, device=["cpu", "cpu"], chunk_size=5)))
    ds = Dataset.from_dict({"q": [sent(5) for _ in range(32)], "d": [sent(9) for _ in range(32)]})
    def rt():
        w = [x.clone() for x in router.parameters()]
        SentenceTransformerTrainer(model=router, args=SentenceTransformerTrainingArguments(output_dir=tempfile.mkdtemp(), max_steps=3, per_device_train_batch_size=8, learning_rate=1e-3, report_to="none", use_cpu=True, router_mapping={"q": "query", "d": "document"}), train_dataset=ds, loss=L.MultipleNegativesRankingLoss(router)).train()
        emb = [n for (n, x), y in zip(router.named_parameters(), w) if "embedding" in n and torch.equal(x, y) and "document" in n]; return emb or None
    check("router training updates both")(rt)
    for inc, side in itertools.product((True, False), ("right", "left")):
        t = tr(); m = SentenceTransformer(modules=[t, Pooling(t.get_embedding_dimension(), "mean", include_prompt=inc)], device="cpu", prompts={"query": "find the best passage: "}); m.tokenizer.padding_side = side
        a = m.encode(TEXTS, prompt_name="query", batch_size=1)
        check(f"prompt include={inc} pad={side}")(lambda: same(a, m.encode(TEXTS, prompt_name="query", batch_size=16), 1e-4))
        d = tempfile.mkdtemp(); m.save_pretrained(d); check(f"prompt include={inc} pad={side} saved")(lambda: same(a, SentenceTransformer(d, device="cpu").encode(TEXTS, prompt_name="query"), 1e-4))
    ce = CrossEncoder(DENSE, num_labels=3, device="cpu"); P = list(zip(TEXTS, TEXTS[::-1])); a = ce.predict(P, apply_softmax=True, batch_size=1)
    check("CE 3 labels batch")(lambda: same(a, ce.predict(P, apply_softmax=True, batch_size=16), 1e-4))
    d = tempfile.mkdtemp(); ce.save_pretrained(d); check("CE 3 labels saved")(lambda: same(a, CrossEncoder(d, device="cpu").predict(P, apply_softmax=True), 1e-4))
    check("ST token embeddings batch")(lambda: same(ref.encode(TEXTS, output_value="token_embeddings", batch_size=1), ref.encode(TEXTS, output_value="token_embeddings", batch_size=16), 1e-4))

if __name__ == "__main__":
    {"encode": encode, "extra": extra}[sys.argv[1]]()
    print("\n==== SUMMARY", len(RES), "checks"); [print(*r) for r in RES if r[0] != "OK "]
