import uvicorn

from adhd_screener.api import create_app

if __name__ == "__main__":
    uvicorn.run(
        create_app(worker=False),
        host="0.0.0.0",  # noqa: S104  # inside the compose network only
        port=8000,
        access_log=False,
        proxy_headers=True,
        forwarded_allow_ips="*",
    )
