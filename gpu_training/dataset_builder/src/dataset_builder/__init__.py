"""Deterministic Dataset Builder package boundary."""

from dataset_builder.config import DatasetBuilderSettings
from dataset_builder.dataset import (
    DatasetBuildConfig,
    DatasetBuildLimits,
    DatasetBundle,
    DeterministicFakeSequenceCounter,
    build_dataset_bundle,
    publish_dataset_bundle,
)
from dataset_builder.filesystem import (
    LocalBundlePublisher,
    LocalOutputWriter,
    LocalSourceReader,
)
from dataset_builder.normalization import (
    PINNED_TOKENIZER_IDENTITY,
    NormalizationLimits,
    SourceDocument,
    SourceIdentity,
    SourceNormalizer,
)
from dataset_builder.pairing import DeterministicFakePairBuilder, PairingService
from dataset_builder.ports import SourceTooLarge
from dataset_builder.tokenization import OffsetMappingTokenizer, TokenizerIdentity

__all__ = [
    "DatasetBuilderSettings",
    "DatasetBuildConfig",
    "DatasetBuildLimits",
    "DatasetBundle",
    "DeterministicFakePairBuilder",
    "DeterministicFakeSequenceCounter",
    "LocalBundlePublisher",
    "LocalOutputWriter",
    "LocalSourceReader",
    "NormalizationLimits",
    "OffsetMappingTokenizer",
    "PINNED_TOKENIZER_IDENTITY",
    "SourceDocument",
    "SourceIdentity",
    "SourceNormalizer",
    "SourceTooLarge",
    "TokenizerIdentity",
    "build_dataset_bundle",
    "publish_dataset_bundle",
    "PairingService",
]

__version__ = "0.1.0"
