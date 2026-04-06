#!/usr/bin/env python3
"""
Authentication helpers for the WDS review web app.
"""

from __future__ import annotations

import hashlib
import hmac
import os
from pathlib import Path
from typing import Optional, TYPE_CHECKING
from urllib.parse import quote

if TYPE_CHECKING:
    from flask import Flask


def resolve_auth_token(cli_value: Optional[str]) -> str:
    token = cli_value or os.environ.get("WDS_REVIEW_AUTH_TOKEN", "")
    token = str(token).strip()
    if not token:
        raise ValueError("Missing auth token. Set --auth-token or env WDS_REVIEW_AUTH_TOKEN before serving the app.")
    return token


def build_session_secret(auth_token: str, db_path: Path, cli_secret: Optional[str]) -> str:
    explicit = cli_secret or os.environ.get("WDS_REVIEW_SESSION_SECRET", "")
    explicit = str(explicit).strip()
    if explicit:
        return explicit
    seed = f"{db_path.resolve()}::{auth_token}"
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


def is_safe_next_path(candidate: str) -> bool:
    if not candidate:
        return False
    return candidate.startswith("/") and not candidate.startswith("//")


def token_digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def init_auth(app: "Flask", auth_token: str, session_secret: str) -> None:
    from flask import Response, jsonify, redirect, render_template, request, session, url_for

    app.secret_key = session_secret
    app.config["AUTH_TOKEN"] = auth_token
    app.config["AUTH_TOKEN_DIGEST"] = token_digest(auth_token)
    app.config["SESSION_COOKIE_HTTPONLY"] = True
    app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

    exempt_endpoints = {"login", "logout", "static"}

    def is_authenticated() -> bool:
        return session.get("review_auth_digest") == app.config["AUTH_TOKEN_DIGEST"]

    def unauthorized_response():
        if request.path.startswith("/api/"):
            return jsonify({"error": "authentication required", "login_url": url_for("login", next=request.full_path)}), 401
        if request.path.startswith("/render/") or request.path.startswith("/cache/"):
            return Response("authentication required", status=401)

        next_path = request.full_path if request.query_string else request.path
        if next_path.endswith("?"):
            next_path = next_path[:-1]
        return redirect(url_for("login", next=next_path))

    @app.before_request
    def require_login():
        endpoint = request.endpoint or ""
        if endpoint in exempt_endpoints:
            return None
        if request.path == "/favicon.ico":
            return None
        if is_authenticated():
            return None
        return unauthorized_response()

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if is_authenticated():
            next_path = request.args.get("next", default="/", type=str)
            return redirect(next_path if is_safe_next_path(next_path) else url_for("index"))

        error = None
        next_path = request.values.get("next", default="/", type=str)
        if request.method == "POST":
            submitted = str(request.form.get("token", "")).strip()
            if hmac.compare_digest(submitted, app.config["AUTH_TOKEN"]):
                session.clear()
                session["review_auth_digest"] = app.config["AUTH_TOKEN_DIGEST"]
                target = next_path if is_safe_next_path(next_path) else url_for("index")
                return redirect(target)
            error = "Invalid token"

        if not is_safe_next_path(next_path):
            next_path = "/"
        return render_template("wds_review_login.html", error=error, next_path=next_path)

    @app.route("/logout", methods=["GET", "POST"])
    def logout():
        session.clear()
        return redirect(url_for("login"))
