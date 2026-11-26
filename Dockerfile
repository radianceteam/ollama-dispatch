# syntax=docker/dockerfile:1
# rust:alpine is musl-native, so a plain release build is a static musl binary
# (x86_64-unknown-linux-musl on amd64 hosts, aarch64-unknown-linux-musl on arm64 hosts).
FROM rust:1.94-alpine AS build
RUN apk add --no-cache musl-dev gcc
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY src ./src
RUN cargo build --release --locked --bin ollama-dispatch

FROM scratch
COPY --from=build /src/target/release/ollama-dispatch /ollama-dispatch
USER 10001:10001
EXPOSE 8080
ENV CONFIG_PATH=/etc/ollama-dispatch/config.json CLIENTS_PATH=/etc/ollama-dispatch/clients.json
ENTRYPOINT ["/ollama-dispatch"]
CMD ["serve"]
