import base64

# IF you change the base image, you need to rebuild all images (run with --force_rebuild)
_LTS_CLONE_TO_SRC = r"""    pub fn clone_to(&self, branch: &Branch, fork_destination_dir: &Path, bare: bool) -> io::Result<String> {
        use std::io::Write;
        use std::process::Stdio;

        let _ = fs::remove_dir_all(&fork_destination_dir); // just in case

        let tmp;
        let fork_git_dir = if bare {
            let init_out = Command::new("git")
                .args(&["init", "--bare"])
                .arg(&fork_destination_dir)
                .output()?;
            check(init_out)?;

            let pack_prefix = fork_destination_dir.join("objects/pack/pack");
            let mut pack_cmd = Command::new("git");
            pack_cmd
                .arg("-C")
                .arg(&self.git_dir)
                .args(&[
                    "-c", "pack.threads=0",
                    "-c", "pack.window=0",
                    "-c", "pack.depth=0",
                    "-c", "pack.compression=1",
                    "pack-objects",
                    "--revs",
                    "-q",
                ])
                .arg(&pack_prefix)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            let mut child = pack_cmd.spawn()?;
            if let Some(mut stdin) = child.stdin.take() {
                writeln!(stdin, "{}", branch.head)?;
            }
            check(child.wait_with_output()?)?;

            git(&fork_destination_dir, &["update-ref", "refs/heads/master", &branch.head])?;
            git(&fork_destination_dir, &["symbolic-ref", "HEAD", "refs/heads/master"])?;
            fork_destination_dir
        } else {
            let mut cmd = Command::new("git");
            cmd.args(&["clone", "--no-local", "--single-branch", "--branch", &branch.name]);
            cmd.arg(&self.git_dir).arg(&fork_destination_dir);
            check(cmd.output()?)?;

            tmp = fork_destination_dir.join(".git");
            git(&tmp, &["update-ref", "HEAD", &branch.head])?;
            git(&tmp, &["checkout", "-B", "master", &branch.head])?;
            &tmp
        };

        let fork_repo_abs = fs::canonicalize(&fork_git_dir)?;
        let fork_url = format!("file://{}", fork_repo_abs.display());

        self.make_cache_shared(&fork_url);

        Ok(fork_url)
    }"""

_DOCKERFILE_BASE = r"""
FROM --platform={platform} ubuntu:20.04

ARG DEBIAN_FRONTEND=noninteractive
ENV TZ=Etc/UTC

ENV RUSTUP_DIST_SERVER="https://rsproxy.cn"
ENV RUSTUP_UPDATE_ROOT="https://rsproxy.cn/rustup"

RUN apt update && apt install -y \
wget \
git \
build-essential \
libffi-dev \
libtiff-dev \
jq \
curl \
locales \
locales-all \
tzdata \
&& rm -rf /var/lib/apt/lists/*

RUN apt-get update && \
    apt-get install -y libssl-dev

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
ENV PATH=/root/.cargo/bin:$PATH
RUN git clone https://github.com/riverLaugh/LTS.git

RUN git config --global http.version HTTP/1.1 && git clone --bare https://github.com/rust-lang/crates.io-index-archive.git
ENV CARGO_REGISTRY_GIT_DIR=/crates.io-index-archive.git

RUN adduser --disabled-password --gecos 'dog' nonroot


RUN apt-get update
RUN apt-get install pkg-config -y
RUN apt-get install python3-pip -y
RUN apt-get install cmake -y
RUN apt-get install protobuf-compiler -y
RUN python3 -c "import base64, pathlib, re; p = pathlib.Path('/LTS/src/lib.rs'); s = p.read_text(); new_fn = base64.b64decode('{lts_clone_to_b64}').decode(); out, n = re.compile(r'    pub fn clone_to\(&self.*?\n    }}', re.DOTALL).subn(new_fn, s, count=1); assert n == 1; p.write_text(out)" && cd /LTS && git checkout main && cargo install --path . --force

"""

_DOCKERFILE_ENV = r"""FROM --platform={platform} rustb.base.{arch}:latest

RUN mkdir -p /root/.cargo && printf '%s\n' \
    '[source.crates-io]' \
    "replace-with = 'rsproxy'" \
    '[source.rsproxy]' \
    'registry = "https://rsproxy.cn/crates.io-index"' \
    '[source.rsproxy-sparse]' \
    'registry = "sparse+https://rsproxy.cn/index/"' \
    '[registries.rsproxy]' \
    'index = "https://rsproxy.cn/crates.io-index"' \
    '[net]' \
    'git-fetch-with-cli = true' \
    > /root/.cargo/config

COPY ./setup_env.sh /root/
RUN chmod +x /root/setup_env.sh
RUN /bin/bash -c "source ~/.bashrc && /root/setup_env.sh"
WORKDIR /testbed/

# Automatically activate the testbed environment
# RUN echo "source /opt/miniconda3/etc/profile.d/conda.sh && conda activate testbed" > /root/.bashrc
"""

_DOCKERFILE_INSTANCE = r"""FROM --platform={platform} {env_image_name}
ENV RUSTUP_DIST_SERVER=https://static.rust-lang.org
ENV RUSTUP_UPDATE_ROOT=https://static.rust-lang.org/rustup
RUN cd ../testbed/
COPY ./setup_repo.sh /root/
RUN /bin/bash /root/setup_repo.sh

WORKDIR /testbed/
"""

_DOCKERFILE_ENV_asterinas = r"""
FROM --platform={platform} asterinas/asterinas:{tag}
# ENV RUSTUP_DIST_SERVER=https://mirrors.tuna.tsinghua.edu.cn/rustup
# ENV RUSTUP_UPDATE_ROOT=https://mirrors.tuna.tsinghua.edu.cn/rustup/rustup

ENV RUSTUP_DIST_SERVER=https://mirror.sjtu.edu.cn/rust-static
ENV RUSTUP_UPDATE_ROOT=https://mirror.sjtu.edu.cn/rust-static/rustup

RUN mkdir -p /root/.cargo && printf '%s\n' \
    '[source.crates-io]' \
    'replace-with = "sjtu"' \
    '' \
    '[source.tuna]' \
    'registry = "https://mirrors.tuna.tsinghua.edu.cn/crates.io-index"' \
    '' \
    '[source.ustc]' \
    'registry = "git://mirrors.ustc.edu.cn/crates.io-index"' \
    '' \
    '[source.sjtu]' \
    'registry = "https://mirrors.sjtug.sjtu.edu.cn/git/crates.io-index"' \
    '' \
    '# rustcc社区' \
    '[source.rustcc]' \
    'registry = "git://crates.rustcc.cn/crates.io-index"' \
    > /root/.cargo/config

COPY ./setup_env.sh /root/
RUN chmod +x /root/setup_env.sh
RUN /bin/bash -c "source ~/.bashrc && /root/setup_env.sh"
"""



_PROXY_ARGS = 'ARG HTTP_PROXY\nARG HTTPS_PROXY\nARG ALL_PROXY\nARG FTP_PROXY\nARG NO_PROXY\nARG http_proxy\nARG https_proxy\nARG all_proxy\nARG ftp_proxy\nARG no_proxy\n'


def _with_proxy_args(dockerfile: str) -> str:
    lines = dockerfile.splitlines(keepends=True)
    first_from = next(i for i, line in enumerate(lines) if line.startswith("FROM "))
    lines.insert(first_from + 1, _PROXY_ARGS)
    return "".join(lines)


def get_dockerfile_base(platform, arch):
    if arch == "arm64":
        conda_arch = "aarch64"
    else:
        conda_arch = arch
    lts_clone_to_b64 = base64.b64encode(_LTS_CLONE_TO_SRC.encode("utf-8")).decode("ascii")
    return _with_proxy_args(_DOCKERFILE_BASE.format(platform=platform, conda_arch=conda_arch, lts_clone_to_b64=lts_clone_to_b64))


def get_dockerfile_env(platform, arch):
    return _with_proxy_args(_DOCKERFILE_ENV.format(platform=platform, arch=arch))


def get_dockerfile_instance(platform, env_image_name):
    return _with_proxy_args(_DOCKERFILE_INSTANCE.format(platform=platform, env_image_name=env_image_name))


def get_dockerfile_env_asterinas(platform, tag):
    return _with_proxy_args(_DOCKERFILE_ENV_asterinas.format(platform=platform, tag=tag))
