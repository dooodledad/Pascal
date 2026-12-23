"""Conformance tests for the delivery-platform boundary (#738).

`delivery/platform.py` declares the surface worker/webhook code uses
through the `DeliveryClient` protocol. Both adapters (`GitHubApp`,
`GitLabClient`) must satisfy it structurally with identical signatures,
and the protocol is runtime-checkable so callers can cheaply assert a
client conforms.
"""

import inspect

from delivery.github import GitHubApp
from delivery.gitlab import GitLabClient
from delivery.platform import DeliveryClient

ADAPTERS = (GitHubApp, GitLabClient)


def _protocol_methods() -> list[str]:
    return sorted(
        name
        for name, value in vars(DeliveryClient).items()
        if not name.startswith("_") and callable(value)
    )


def test_delivery_client_is_runtime_checkable():
    """Regression #738: without @runtime_checkable, isinstance(...,
    DeliveryClient) raised TypeError, so the worker getattr-probed the
    surface instead of asserting conformance."""
    assert isinstance(object.__new__(GitHubApp), DeliveryClient)
    assert isinstance(object.__new__(GitLabClient), DeliveryClient)
    assert not isinstance(object(), DeliveryClient)


_EXPECTED_PROTOCOL_METHODS = {
    "compare_pull_files",
    "create_issue_comment",
    "create_review",
    "create_status",
    "get_file_contents",
    "get_issue",
    "get_pull_request",
    "list_directory",
    "list_open_pull_requests",
    "list_pull_files",
    "list_review_comments",
    "list_reviews",
    "search_code",
}


def test_protocol_declares_exactly_the_expected_methods():
    """Pin the exact protocol surface (#738 review): a lower bound
    (>= 12) silently tolerated removed declarations, dropping a
    requirement every adapter and isinstance() caller relies on.
    Additions and removals must both update this set deliberately."""
    assert set(_protocol_methods()) == _EXPECTED_PROTOCOL_METHODS


def test_both_adapters_match_protocol_signatures():
    """Regression #738: every method the protocol declares must exist on
    both adapters with the same signature, catching adapter drift at test
    time instead of the first call site that touches a changed method."""
    methods = _protocol_methods()
    assert set(methods) == _EXPECTED_PROTOCOL_METHODS, methods
    for name in methods:
        proto_sig = inspect.signature(getattr(DeliveryClient, name))
        for cls in ADAPTERS:
            impl = getattr(cls, name, None)
            assert callable(impl), f"{cls.__name__} is missing {name}"
            assert inspect.signature(impl) == proto_sig, (cls.__name__, name)
