"""Advanced Neural Training Studio support for the Kasparov Academy.

Stores reproducible experiment metadata and real PyTorch telemetry in SQLite.
No third-party dependency is required by this module.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import statistics
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1


@contextmanager
def _connect(db_path: Path):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=20)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def initialize(db_path: Path) -> None:
    with _connect(db_path) as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS experiments (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            created_at TEXT NOT NULL,
            finished_at TEXT,
            state TEXT NOT NULL,
            config_json TEXT NOT NULL,
            dataset_fingerprint TEXT,
            best_epoch INTEGER,
            best_validation_accuracy REAL,
            best_validation_loss REAL,
            model_path TEXT,
            notes TEXT
        );
        CREATE TABLE IF NOT EXISTS epoch_metrics (
            experiment_id TEXT NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
            epoch INTEGER NOT NULL,
            recorded_at TEXT NOT NULL,
            train_loss REAL,
            train_accuracy REAL,
            validation_loss REAL,
            validation_accuracy REAL,
            generalization_gap REAL,
            learning_rate REAL,
            epoch_seconds REAL,
            samples_per_second REAL,
            gradient_norm REAL,
            gradient_max REAL,
            weight_mean REAL,
            weight_std REAL,
            weight_min REAL,
            weight_max REAL,
            parameter_count INTEGER,
            layer_stats_json TEXT NOT NULL,
            PRIMARY KEY(experiment_id, epoch)
        );
        CREATE INDEX IF NOT EXISTS idx_epoch_metrics_experiment
        ON epoch_metrics(experiment_id, epoch);
        """)


def file_fingerprint(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    for item in files:
        digest.update(str(item.relative_to(path) if path.is_dir() else item.name).encode("utf-8"))
        with item.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def start_experiment(db_path: Path, config: dict[str, Any], dataset_path: Path,
                     name: str | None = None) -> str:
    initialize(db_path)
    experiment_id = "KAS-" + time.strftime("%Y%m%d") + "-" + uuid.uuid4().hex[:8].upper()
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    fingerprint = file_fingerprint(dataset_path)
    with _connect(db_path) as db:
        db.execute("""
            INSERT INTO experiments
            (id,name,created_at,state,config_json,dataset_fingerprint)
            VALUES (?,?,?,?,?,?)
        """, (experiment_id, name or experiment_id, now, "running",
              json.dumps(config, ensure_ascii=False, sort_keys=True), fingerprint))
    return experiment_id


def _tensor_stats(tensor: Any) -> dict[str, Any]:
    values = tensor.detach().float()
    if values.numel() == 0:
        return {"count": 0}
    return {
        "count": int(values.numel()),
        "mean": float(values.mean().item()),
        "std": float(values.std(unbiased=False).item()),
        "min": float(values.min().item()),
        "max": float(values.max().item()),
        "abs_mean": float(values.abs().mean().item()),
    }


def collect_model_stats(model: Any) -> dict[str, Any]:
    """Collect compact, real per-layer parameter and gradient statistics."""
    layers: list[dict[str, Any]] = []
    total_parameters = 0
    gradient_norm_squared = 0.0
    gradient_max = 0.0
    weight_sum = 0.0
    weight_squared_sum = 0.0
    weight_count = 0
    weight_min = float("inf")
    weight_max = float("-inf")
    for name, parameter in model.named_parameters():
        count = int(parameter.numel())
        total_parameters += count
        stats = _tensor_stats(parameter)
        weight_sum += float(parameter.detach().float().sum().item())
        weight_squared_sum += float((parameter.detach().float() ** 2).sum().item())
        weight_count += count
        weight_min = min(weight_min, stats["min"])
        weight_max = max(weight_max, stats["max"])
        grad = _tensor_stats(parameter.grad) if parameter.grad is not None else None
        if parameter.grad is not None:
            grad_tensor = parameter.grad.detach().float()
            gradient_norm_squared += float(torch_norm(grad_tensor) ** 2)
            gradient_max = max(gradient_max, abs(grad["max"]), abs(grad["min"]))
        layers.append({
            "name": name,
            "shape": list(parameter.shape),
            "parameters": count,
            "weight": stats,
            "gradient": grad,
        })
    mean = weight_sum / weight_count if weight_count else None
    variance = max(0.0, weight_squared_sum / weight_count - mean * mean) if weight_count else None
    return {
        "parameter_count": total_parameters,
        "gradient_norm": math.sqrt(gradient_norm_squared) if gradient_norm_squared else None,
        "gradient_max": gradient_max if gradient_norm_squared else None,
        "weight_mean": mean,
        "weight_std": math.sqrt(variance) if variance is not None else None,
        "weight_min": weight_min if weight_count else None,
        "weight_max": weight_max if weight_count else None,
        "layers": layers,
    }


def torch_norm(tensor: Any) -> float:
    """Return the true L2 norm without importing torch at module load time."""
    return float(tensor.norm(p=2).item())


def record_epoch(db_path: Path, experiment_id: str, row: dict[str, Any],
                 elapsed_seconds: float, samples: int, learning_rate: float,
                 model_stats: dict[str, Any]) -> None:
    gap = row["train_accuracy"] - row["validation_accuracy"]
    with _connect(db_path) as db:
        db.execute("""
        INSERT OR REPLACE INTO epoch_metrics (
          experiment_id,epoch,recorded_at,train_loss,train_accuracy,
          validation_loss,validation_accuracy,generalization_gap,
          learning_rate,epoch_seconds,samples_per_second,gradient_norm,
          gradient_max,weight_mean,weight_std,weight_min,weight_max,
          parameter_count,layer_stats_json
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (
            experiment_id, row["epoch"], time.strftime("%Y-%m-%dT%H:%M:%S"),
            row["train_loss"], row["train_accuracy"], row["validation_loss"],
            row["validation_accuracy"], gap, learning_rate, elapsed_seconds,
            samples / elapsed_seconds if elapsed_seconds > 0 else None,
            model_stats.get("gradient_norm"), model_stats.get("gradient_max"),
            model_stats.get("weight_mean"), model_stats.get("weight_std"),
            model_stats.get("weight_min"), model_stats.get("weight_max"),
            model_stats.get("parameter_count"),
            json.dumps(model_stats.get("layers", []), ensure_ascii=False),
        ))


def finish_experiment(db_path: Path, experiment_id: str, state: str,
                      best_epoch: int | None, best_accuracy: float | None,
                      best_loss: float | None, model_path: str | None) -> None:
    with _connect(db_path) as db:
        db.execute("""
        UPDATE experiments SET finished_at=?, state=?, best_epoch=?,
          best_validation_accuracy=?, best_validation_loss=?, model_path=?
        WHERE id=?
        """, (time.strftime("%Y-%m-%dT%H:%M:%S"), state, best_epoch,
              best_accuracy, best_loss, model_path, experiment_id))


def _diagnosis(metrics: list[dict[str, Any]]) -> list[dict[str, str]]:
    if not metrics:
        return [{"level": "info", "code": "NO_HISTORY",
                 "message": "Ainda não existem épocas registradas."}]
    latest = metrics[-1]
    notes: list[dict[str, str]] = []
    if len(metrics) >= 3:
        recent = metrics[-3:]
        train_down = recent[-1]["train_loss"] < recent[0]["train_loss"]
        val_up = recent[-1]["validation_loss"] > recent[0]["validation_loss"]
        gap = latest.get("generalization_gap") or 0
        if train_down and val_up and gap > 0.15:
            notes.append({"level": "warning", "code": "POSSIBLE_OVERFITTING",
                          "message": "A perda de treino caiu enquanto a perda de validação subiu, com diferença relevante de acurácia. Há sinal de possível sobreajuste; confirme com mais épocas e análise dos dados."})
    if latest.get("gradient_norm") is not None:
        if not math.isfinite(latest["gradient_norm"]):
            notes.append({"level": "danger", "code": "NONFINITE_GRADIENT",
                          "message": "Foi detectado gradiente não finito."})
        elif latest["gradient_norm"] > 1000:
            notes.append({"level": "warning", "code": "LARGE_GRADIENT",
                          "message": "Norma do gradiente muito elevada; investigue instabilidade."})
    if not notes:
        notes.append({"level": "success", "code": "NO_RULE_TRIGGERED",
                      "message": "Nenhuma regra de alerta foi acionada. Isso não garante boa generalização."})
    return notes


def experiment_detail(db_path: Path, experiment_id: str) -> dict[str, Any] | None:
    initialize(db_path)
    with _connect(db_path) as db:
        exp = db.execute("SELECT * FROM experiments WHERE id=?", (experiment_id,)).fetchone()
        if not exp:
            return None
        rows = db.execute(
            "SELECT * FROM epoch_metrics WHERE experiment_id=? ORDER BY epoch",
            (experiment_id,)
        ).fetchall()
    metrics = []
    for row in rows:
        item = dict(row)
        item["layer_stats"] = json.loads(item.pop("layer_stats_json") or "[]")
        metrics.append(item)
    return {
        "experiment": {**dict(exp), "config": json.loads(exp["config_json"])},
        "history": metrics,
        "diagnostics": _diagnosis(metrics),
    }


def list_experiments(db_path: Path) -> list[dict[str, Any]]:
    initialize(db_path)
    with _connect(db_path) as db:
        rows = db.execute("""
          SELECT id,name,created_at,finished_at,state,best_epoch,
                 best_validation_accuracy,best_validation_loss,model_path
          FROM experiments ORDER BY created_at DESC
        """).fetchall()
    return [dict(row) for row in rows]


def compare_experiments(db_path: Path, ids: list[str]) -> list[dict[str, Any]]:
    return [detail for experiment_id in ids
            if (detail := experiment_detail(db_path, experiment_id)) is not None]


def explain_metric(metric: str) -> dict[str, str]:
    explanations = {
        "train_loss": ("Perda de treinamento", "Erro médio calculado nas posições usadas para atualizar os pesos. Menor costuma ser melhor, mas cair sozinho não prova generalização."),
        "validation_loss": ("Perda de validação", "Erro em partidas separadas do treinamento. Ajuda a medir generalização; não deve ser usada para atualizar os pesos."),
        "train_accuracy": ("Acurácia de treinamento", "Proporção de posições em que o lance de maior pontuação coincide com o lance registrado."),
        "validation_accuracy": ("Acurácia de validação", "Mesma medida em partidas reservadas. Não é Elo nem força de jogo."),
        "generalization_gap": ("Diferença de generalização", "Acurácia de treino menos acurácia de validação. Uma diferença grande pode indicar sobreajuste."),
        "gradient_norm": ("Norma dos gradientes", "Magnitude agregada das derivadas que orientam a atualização dos parâmetros."),
        "weight_std": ("Dispersão dos pesos", "Desvio-padrão dos pesos. É um resumo estatístico, não uma explicação semântica do que cada peso representa."),
    }
    title, description = explanations.get(metric, ("Métrica", "Indicador numérico do treinamento."))
    return {"title": title, "description": description}
