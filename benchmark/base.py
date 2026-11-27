"""Base classes and interfaces for benchmark evaluation."""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import hashlib
import pandas as pd
import json
import os
import warnings
import csv
from pathlib import Path
from datasets import load_dataset
from tqdm import tqdm
import torch
import sys
import dataclasses

from sparse_attention_hub.adapters.base import Request, RequestResponse, ModelAdapter
from .utils import save_dataframe_to_csv, make_serializable
from .utils.provenance import code_provenance, stable_hash

# Per-context-group predictions, appended as each group finishes (resume support).
CHECKPOINT_FILE = "predictions_checkpoint.jsonl"
CHECKPOINT_SCHEMA = 1


class Benchmark(ABC):
    """Abstract base class for benchmark evaluation.

    This class provides a framework for running benchmarks with sparse attention models.
    Subclasses must override the class attributes and implement the post_run_evaluate method.

    Todo:
        * Add support for generation_kwargs to be passed to adapter.process_request()
        * Add support for answer_prefix handling in request processing
        * Add support for passing max_context_length to the adapter.process_request()

    Attributes:
        all_datasets: List of all available datasets for this benchmark (to be overridden)
        benchmark_name: Name identifier for the benchmark (to be overridden)
        huggingface_dataset_id: HuggingFace dataset identifier (to be overridden)
        subsets_to_run: List of dataset names to run (subset of all_datasets)

    Example:
        >>> class MyBenchmark(Benchmark):
        ...     all_datasets = ["task1", "task2"]
        ...     benchmark_name = "my_benchmark"
        ...     huggingface_dataset_id = "my_org/my_dataset"
        ...     
        ...     def post_run_evaluate(self, results_df):
        ...         return {"accuracy": 0.95}
        >>> 
        >>> benchmark = MyBenchmark(subsets_to_run=["task1"])
        >>> results = benchmark.run_benchmark(adapter, result_dir="/path/to/results", generation_kwargs={"max_new_tokens": 50}, request_kwargs={"max_context_length": 1024})
    """

    # Class attributes to be overridden in subclasses
    all_datasets: List[str] = []
    benchmark_name: str = ""
    huggingface_dataset_id: str = ""

    def __init__(self, subsets_to_run: Optional[List[str]] = None) -> None:
        """Initialize benchmark with subset of datasets to run.

        Args:
            subsets_to_run: Optional list of dataset names to run. If None, uses all_datasets.

        Raises:
            ValueError: If any subset in subsets_to_run is not in all_datasets.
        """
        if not self.all_datasets:
            raise ValueError(f"Subclass {self.__class__.__name__} must define all_datasets")
        if not self.benchmark_name:
            raise ValueError(f"Subclass {self.__class__.__name__} must define benchmark_name")
        if not self.huggingface_dataset_id:
            raise ValueError(f"Subclass {self.__class__.__name__} must define huggingface_dataset_id")

        if subsets_to_run is None:
            self.subsets_to_run = self.all_datasets.copy()
        else:
            self._validate_subsets(subsets_to_run)
            self.subsets_to_run = subsets_to_run.copy()

    def _validate_subsets(self, subsets: List[str]) -> None:
        """Validate that requested subsets exist in all_datasets.

        Args:
            subsets: List of subset names to validate.

        Raises:
            ValueError: If any subset is not in all_datasets.
        """
        invalid_subsets: set[str] = set(subsets) - set(self.all_datasets)
        if invalid_subsets:
            raise ValueError(
                f"Invalid subsets: {invalid_subsets}. "
                f"Available datasets: {self.all_datasets}"
            )

    def get_available_datasets(self) -> List[str]:
        """Return list of all available datasets for this benchmark.

        Returns:
            Copy of all_datasets list.
        """
        return self.all_datasets.copy()

    def _load_datasets(self) -> pd.DataFrame:
        """Load and combine all specified datasets into a single DataFrame.

        Returns:
            Combined pandas DataFrame with all samples from subsets_to_run.

        Raises:
            Exception: If dataset loading fails.
        """
        try:
            # Load the full dataset
            dataset = load_dataset(self.huggingface_dataset_id, split="test")
            df: pd.DataFrame = dataset.to_pandas()
            
            # Filter to only include subsets we want to run
            if "task" in df.columns:
                # Filter by task column if it exists
                df = df[df["task"].isin(self.subsets_to_run)]
            else:
                # If no task column, assume the dataset only contains our subsets
                # This is a simplified assumption based on user guidance
                pass
            
            return df
            
        except Exception as e:
            raise Exception(f"Failed to load dataset {self.huggingface_dataset_id}: {str(e)}")

    def _validate_dataset_size(self, df: pd.DataFrame) -> None:
        """Validate dataset size and warn if too large.

        Args:
            df: DataFrame to validate.
        """
        if len(df) > 10000:
            warnings.warn(
                f"Dataset has {len(df)} rows (>10K). Repository not expected to handle "
                "large datasets. If needed, request this feature.",
                UserWarning
            )

    @staticmethod
    def _group_key(context: str, questions: List[str], answer_prefix: Any) -> str:
        """Identity of one context group's prompt, for checkpoint matching."""
        text = json.dumps([context, questions, answer_prefix], default=str)
        return hashlib.sha256(text.encode()).hexdigest()

    @staticmethod
    def _load_checkpoint(path: Path, identity: str) -> Dict[str, List[Any]]:
        """Read completed groups; refuse a checkpoint from another run identity.

        A crash can leave the final line incomplete; it is ignored and redone.
        """
        lines = path.read_text().splitlines()
        if not lines:
            return {}
        header = json.loads(lines[0])
        if header.get("schema") != CHECKPOINT_SCHEMA or header.get("identity_sha256") != identity:
            raise RuntimeError(
                f"{path} was written by a different configuration or code version. "
                "Use a new result directory, or delete the checkpoint to start over."
            )
        completed: Dict[str, List[Any]] = {}
        for number, line in enumerate(lines[1:], start=2):
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                if number == len(lines):
                    break  # Interrupted while writing the last group.
                raise RuntimeError(f"Corrupt checkpoint line {number} in {path}")
            completed[entry["key"]] = entry["responses"]
        return completed

    @staticmethod
    def _append_checkpoint(path: Path, record: Dict[str, Any]) -> None:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def _process_all_requests(
        self,
        adapter: ModelAdapter,
        dataset_df: pd.DataFrame,
        generation_kwargs: Dict[str, Any],
        request_kwargs: Dict[str, Any],
        checkpoint_path: Optional[Path] = None,
        checkpoint_identity: Optional[str] = None,
    ) -> pd.DataFrame:
        """Process all samples through the model adapter using context grouping for efficiency.

        Args:
            adapter: Model adapter implementing ModelHubAdapterInterface.
            dataset_df: DataFrame containing the benchmark dataset.
            generation_kwargs: Generation settings; not modified.
            request_kwargs: Request settings such as max_requests.
            checkpoint_path: Optional JSONL file. Each finished context group's
                responses are appended (and fsynced) immediately; groups already
                in the file are not regenerated when a run is restarted.
            checkpoint_identity: Hash of the run's configuration and code. A
                checkpoint written under another identity is refused.

        Returns:
            DataFrame with added 'predicted_answer' column.
        """
        completed: Dict[str, List[Any]] = {}
        if checkpoint_path is not None:
            checkpoint_path = Path(checkpoint_path)
            if checkpoint_identity is None:
                raise ValueError("checkpoint_identity is required with checkpoint_path")
            if checkpoint_path.exists():
                completed = self._load_checkpoint(checkpoint_path, checkpoint_identity)
                if completed:
                    print(f"Resuming: {len(completed)} context groups already in {checkpoint_path}")
            if not checkpoint_path.exists() or not checkpoint_path.read_text():
                self._append_checkpoint(
                    checkpoint_path,
                    {"schema": CHECKPOINT_SCHEMA, "identity_sha256": checkpoint_identity},
                )

        max_requests = request_kwargs.get("max_requests", sys.maxsize)
        # Read once: each group gets its own copy, so one group's cap never
        # shrinks the cap of the groups after it.
        requested_max_new_tokens = generation_kwargs.get("max_new_tokens", sys.maxsize)

        # Initialize predicted_answer column
        dataset_df = dataset_df.copy()
        dataset_df["predicted_answer"] = None

        # Truncate dataset to max_requests
        dataset_df = dataset_df.head(max_requests)
        
        
        # Group by context for efficiency (following HashAttention approach)
        df_context = dataset_df.groupby("context")
        
        # Track total questions processed
        total_questions = len(dataset_df)
        questions_processed = 0

        pbar = tqdm(df_context, desc="Processing contexts", total=dataset_df["context"].nunique())
        for idx, (context, df_group) in enumerate(pbar):
            questions: List[str] = df_group["question"].to_list()
            questions_processed += len(questions)
            # Update progress bar suffix to show number of questions
            pbar.set_postfix({
                'ctx': idx+1,
                'q': len(questions),
                'total_q': f"{questions_processed}/{total_questions}"
            })
            # Create request using current adapter interface (simplified)
            answer_prefix = df_group["answer_prefix"].iloc[0]
            key = self._group_key(context, questions, answer_prefix)
            if key in completed:
                dataset_df.loc[df_group.index, "predicted_answer"] = completed[key]
                continue
            request: Request = Request(context=context, questions=questions, answer_prefix=answer_prefix)

            # using the first record for getting max new tokens
            max_new_tokens = df_group["max_new_tokens"].iloc[0]
            group_generation_kwargs = dict(generation_kwargs)
            group_generation_kwargs["max_new_tokens"] = min(
                requested_max_new_tokens, max_new_tokens
            )

            # Process through adapter
            response: RequestResponse = adapter.process_request(
                request, group_generation_kwargs, request_kwargs
            )

            # Assign responses back to DataFrame
            if isinstance(response.responses, list):
                responses = list(response.responses)
            else:
                # Single response case
                responses = [response.responses] * len(df_group)
            dataset_df.loc[df_group.index, "predicted_answer"] = responses
            if checkpoint_path is not None:
                self._append_checkpoint(checkpoint_path, {"key": key, "responses": responses})

            # Memory cleanup for large contexts
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        return dataset_df

    def run_benchmark(
        self, 
        adapter: ModelAdapter, 
        result_dir: str,
        generation_kwargs: Optional[Dict[str, Any]] = None,
        request_kwargs: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Main orchestration method for running complete benchmark.

        Args:
            adapter: Model adapter implementing ModelHubAdapterInterface.
            result_dir: Directory to save results.
            generation_kwargs: Parameters for model inference/generation.
            request_kwargs: Parameters for request processing (e.g., max_context_length).

        Returns:
            Dictionary containing evaluation results and metadata.
        """
        # Set default values if not provided
        if generation_kwargs is None:
            generation_kwargs = {}
        if request_kwargs is None:
            request_kwargs = {}
            
        # Create result directory if it doesn't exist
        result_path: Path = Path(result_dir)
        result_path.mkdir(parents=True, exist_ok=True)
        
        # Load datasets
        print(f"Loading {self.benchmark_name} datasets: {self.subsets_to_run}")
        dataset_df: pd.DataFrame = self._load_datasets()
        print(f"Loaded {len(dataset_df)} samples")
        # Validate dataset size
        self._validate_dataset_size(dataset_df)
        
        # Everything that determines the predictions. A restart resumes from the
        # per-group checkpoint only if this identity is unchanged.
        model_name = getattr(adapter, "model_name", None)
        sparse_attention_config = getattr(adapter, "sparse_attention_config", None)
        provenance = code_provenance()
        run_identity = {
            "benchmark_name": self.benchmark_name,
            "subsets_to_run": self.subsets_to_run,
            "huggingface_dataset_id": self.huggingface_dataset_id,
            "model_name": model_name if isinstance(model_name, str) else None,
            "model_kwargs": getattr(adapter, "model_kwargs", {}),
            "tokenizer_kwargs": getattr(adapter, "tokenizer_kwargs", {}),
            "sparse_attention_config": sparse_attention_config,
            "generation_kwargs": generation_kwargs,
            "request_kwargs": request_kwargs,
            "code": provenance,
        }
        run_identity_sha256 = stable_hash(run_identity)

        # Process all requests through the adapter
        print("Processing requests through adapter...")
        results_df: pd.DataFrame = self._process_all_requests(
            adapter,
            dataset_df,
            generation_kwargs,
            request_kwargs,
            checkpoint_path=result_path / CHECKPOINT_FILE,
            checkpoint_identity=run_identity_sha256,
        )
        
        # Compute evaluation metrics
        print("Computing evaluation metrics...")
        metrics: Dict[str, Any] = self.post_run_evaluate(results_df)
        
        # Save results
        raw_results_path: Path = result_path / "raw_results.csv"
        save_dataframe_to_csv(results_df, str(raw_results_path), index=False)
        print(f"Saved raw results to {raw_results_path}")
        
        # Save metrics
        metrics_path: Path = result_path / "metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"Saved metrics to {metrics_path}")
        
        # Save configuration parameters
        config_path: Path = result_path / "config.json"
        
        config_data = {
            "model_kwargs": make_serializable(getattr(adapter, 'model_kwargs', {})),
            "tokenizer_kwargs": make_serializable(getattr(adapter, 'tokenizer_kwargs', {})),
            "sparse_attention_config": make_serializable(getattr(adapter, 'sparse_attention_config', None)),
            "generation_kwargs": make_serializable(generation_kwargs),
            "request_kwargs": make_serializable(request_kwargs),
            "benchmark_name": self.benchmark_name,
            "subsets_to_run": self.subsets_to_run,
            "huggingface_dataset_id": self.huggingface_dataset_id,
            # Provenance: executor resume refuses to reuse results whose config
            # hash or code version differ from the current run.
            "code_provenance": provenance,
            "sparse_attention_config_sha256": stable_hash(sparse_attention_config),
            "run_identity_sha256": run_identity_sha256,
        }
        with open(config_path, "w") as f:
            json.dump(config_data, f, indent=2)
        print(f"Saved configuration to {config_path}")
        
        return metrics

    @abstractmethod
    def post_run_evaluate(self, results_df: pd.DataFrame) -> Dict[str, Any]:
        """Compute evaluation metrics on benchmark results.

        This method must be implemented by subclasses to provide benchmark-specific
        evaluation logic.

        Args:
            results_df: DataFrame containing input data and model outputs with columns:
                - context: The input context
                - question: The input question  
                - predicted_answer: Model's predicted answer
                - Plus any other columns from the original dataset

        Returns:
            Dictionary containing computed metrics (e.g., {"accuracy": 0.95, "f1": 0.88}).
        """
        pass



