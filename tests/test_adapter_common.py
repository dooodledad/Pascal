"""One table of bad inputs and odd payloads, run against both platform clients.

Error messages are compared exactly: callers and logs see them.
"""

import base64

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from delivery.github import GitHubApp
from delivery.gitlab import GitLabClient

SHA = "a" * 40


@pytest.fixture(scope="module")
def key_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("key") / "app.pem"
    path.write_bytes(
        rsa.generate_private_key(public_exponent=65537, key_size=2048).private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return path


@pytest.fixture(params=["github", "gitlab"])
def client(request, key_path):
    """An adapter whose transport fails the test unless a case stubs it."""
    if request.param == "github":
        adapter = GitHubApp(app_id="1", private_key_path=key_path)
    else:
        adapter = GitLabClient("token")

    def no_network(*args, **kwargs):
        raise AssertionError("validation must happen before any request")

    adapter._api_json = no_network
    return adapter


def _message(call):
    with pytest.raises(ValueError) as error:
        call()
    return str(error.value)


@pytest.mark.parametrize("path", ["", "/etc/passwd", "a/../b", "./a", None])
def test_content_paths_must_stay_inside_the_repository(client, path):
    for method in (client.get_file_contents, client.list_directory):
        assert _message(lambda: method("owner/repo", path, SHA, 1)) == (
            "contents path must be repository-relative"
        )


@pytest.mark.parametrize("ref", ["main", "a" * 39, "g" * 40, None])
def test_refs_must_be_full_shas(client, ref):
    for method in (client.get_file_contents, client.list_directory):
        assert _message(lambda: method("owner/repo", "a.py", ref, 1)) == (
            "contents ref must be a 40- or 64-character hex SHA"
        )
    assert _message(
        lambda: client.compare_pull_files("owner/repo", 1, 1, ref, SHA)
    ) == ("compare ref must be a 40- or 64-character hex SHA")


@pytest.mark.parametrize("number", [0, -1, True, "1", None])
def test_pr_numbers_must_be_positive_integers(client, number):
    for method in (
        client.list_pull_files,
        client.list_reviews,
        client.list_review_comments,
    ):
        assert _message(lambda: method("owner/repo", number, 1)) == (
            "PR number must be a positive integer"
        )


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode()


@pytest.mark.parametrize(
    "record, expected",
    [
        ({"content": _b64(b"hi\n")}, "hi\n"),
        ({"content": _b64(b"hi") + "\n"}, "hi"),
        ({"content": _b64(b"hi"), "size": 65537}, None),
        ({"content": _b64(b"x" * 65537), "size": 1}, None),
        ({"content": _b64(b"hi"), "encoding": "utf-8"}, None),
        ({"content": 7}, None),
        ({"content": "####"}, None),
        ({"content": _b64(b"a\x00b")}, None),
        ({"content": _b64(b"\xff\xfe")}, None),
    ],
)
def test_file_contents_are_decoded_or_dropped(client, record, expected):
    full = {"type": "file", "encoding": "base64", "size": 2, **record}
    client._api_json = lambda *args, **kwargs: full
    assert client.get_file_contents("owner/repo", "a.py", SHA, 1) == expected


def test_directory_listings_keep_only_plain_file_names(client):
    kind = "file" if isinstance(client, GitHubApp) else "blob"
    entries = [
        {"type": kind, "name": name} for name in ("a.py", "x/y", "..", ".", "", 7)
    ]
    entries += [{"type": "tree", "name": "sub"}, {"type": kind}]
    client._api_json = lambda *args, **kwargs: entries
    assert client.list_directory("owner/repo", "src", SHA, 1) == ["a.py"]
