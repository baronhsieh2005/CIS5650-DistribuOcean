#include "webSocketServer.hpp"

#include <boost/asio/buffer.hpp>
#include <boost/beast/core.hpp>
#include <boost/beast/websocket.hpp>
#include <chrono>
#include <deque>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <syncstream>
#include <utility>

namespace asio = boost::asio;
namespace beast = boost::beast;
namespace websocket = beast::websocket;
using asio::ip::tcp;

class Boids::WebSocketServer::Session : public std::enable_shared_from_this<Session> {
public:
    Session(tcp::socket socket, ClientId clientId, const std::shared_ptr<WebSocketServer> &server)
        : socket(std::move(socket)), clientId(clientId), server(server),
        maxQueuedMessages(server->maxQueuedMessages), maxMessageBytes(server->maxMessageBytes) {}

    void start() {
        socket.set_option(websocket::stream_base::timeout::suggested(beast::role_type::server));
        socket.read_message_max(maxMessageBytes);
        socket.binary(true);
        socket.async_accept([self = shared_from_this()](beast::error_code error) {
            if (self->closed) return;
            if (error) {
                self->close("WebSocket handshake failed", error);
                return;
            }

            self->connected = true;
            try {
                std::osyncstream(std::cerr) << "[network-s1] component=websocket event=open client="
                    << self->clientId << '\n';
            } catch (...) {}
            self->readNext();
            if (auto owner = self->server.lock(); owner && owner->onConnected) {
                owner->onConnected(self->clientId);
            }
        });
    }

    bool send(std::vector<std::byte> message) {
        if (!connected || closed) {
            return false;
        }
        lastSendBytes = message.size();
        if (message.size() > maxMessageBytes || outgoingMessages.size() >= maxQueuedMessages) {
            close(message.size() > maxMessageBytes ? "outgoing message exceeds byte limit" :
                "outgoing message queue limit reached");
            return false;
        }

        outgoingMessages.push_back(std::move(message));
        if (outgoingMessages.size() == 1) {
            writeNext();
        }
        return true;
    }

    void close(const char *reason, beast::error_code cause = {}) {
        if (closed) {
            return;
        }
        closed = true;
        const double elapsed = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - createdAt).count();
        try {
            std::osyncstream log(std::cerr);
            log << "[network-s1] component=websocket event=close client=" << clientId
                << " reason=" << std::quoted(reason) << " connectionMs=" << elapsed
                << " connected=" << connected << " queuedMessages=" << outgoingMessages.size()
                << " maxQueuedMessages=" << maxQueuedMessages << " maxMessageBytes=" << maxMessageBytes
                << " receivedMessages=" << receivedMessages << " receivedBytes=" << receivedBytes
                << " writtenMessages=" << writtenMessages << " writtenBytes=" << writtenBytes
                << " lastReadBytes=" << lastReadBytes << " lastSendBytes=" << lastSendBytes;
            if (cause) {
                log << " errorCategory=" << std::quoted(cause.category().name())
                    << " errorValue=" << cause.value() << " errorMessage=" << std::quoted(cause.message());
            }
            if (cause == websocket::error::closed) {
                log << " peerCloseCode=" << static_cast<unsigned>(socket.reason().code);
            }
            log << '\n';
        } catch (...) {
            // Logging must not prevent the original transport cleanup.
        }
        beast::error_code error;
        auto &transport = beast::get_lowest_layer(socket).socket();
        transport.shutdown(tcp::socket::shutdown_both, error);
        transport.close(error);

        if (auto owner = server.lock()) {
            owner->removeClient(clientId, connected);
        }
    }

private:
    void readNext() {
        socket.async_read(incomingMessage, [self = shared_from_this()](beast::error_code error, std::size_t bytes) {
            if (self->closed) return;
            if (error) {
                self->close(error == websocket::error::closed ? "peer WebSocket close frame" :
                    "WebSocket read failed", error);
                return;
            }
            ++self->receivedMessages;
            self->receivedBytes += bytes;
            self->lastReadBytes = bytes;

            auto owner = self->server.lock();
            if (!owner || !owner->onMessage || !self->socket.got_binary()) {
                self->close(!owner ? "WebSocket owner unavailable" : !owner->onMessage ?
                    "unexpected application message; no handler" : "unexpected application message; expected binary");
                return;
            }

            const auto data = self->incomingMessage.data();
            const std::span<const std::byte> message(
                static_cast<const std::byte *>(data.data()), data.size());
            const bool accepted = owner->onMessage(self->clientId, message);
            self->incomingMessage.consume(self->incomingMessage.size());
            if (self->closed) return;
            if (!accepted) {
                self->close("application rejected message");
                return;
            }
            self->readNext();
        });
    }

    void writeNext() {
        socket.async_write(asio::buffer(outgoingMessages.front()),
            [self = shared_from_this()](beast::error_code error, std::size_t bytes) {
                if (self->closed) return;
                if (error) {
                    self->close("WebSocket write failed", error);
                    return;
                }
                ++self->writtenMessages;
                self->writtenBytes += bytes;

                self->outgoingMessages.pop_front();
                if (!self->outgoingMessages.empty()) {
                    self->writeNext();
                }
            });
    }

    websocket::stream<beast::tcp_stream> socket;
    ClientId clientId;
    std::weak_ptr<WebSocketServer> server;
    const std::size_t maxQueuedMessages;
    const std::size_t maxMessageBytes;
    beast::flat_buffer incomingMessage;
    std::deque<std::vector<std::byte>> outgoingMessages;
    const std::chrono::steady_clock::time_point createdAt = std::chrono::steady_clock::now();
    uint64_t receivedMessages = 0;
    uint64_t receivedBytes = 0;
    uint64_t writtenMessages = 0;
    uint64_t writtenBytes = 0;
    std::size_t lastReadBytes = 0;
    std::size_t lastSendBytes = 0;
    bool connected = false;
    bool closed = false;
};

Boids::WebSocketServer::WebSocketServer(asio::io_context &ioContext, const tcp::endpoint &endpoint,
    std::size_t maxQueuedMessages, std::size_t maxMessageBytes,
    ClientCallback onConnected, ClientCallback onDisconnected, MessageCallback onMessage)
    : acceptor(ioContext), maxQueuedMessages(maxQueuedMessages), maxMessageBytes(maxMessageBytes),
    onConnected(std::move(onConnected)), onDisconnected(std::move(onDisconnected)),
    onMessage(std::move(onMessage)) {
    if (maxQueuedMessages == 0 || maxMessageBytes == 0) {
        throw std::invalid_argument("WebSocket message limits must be positive");
    }
    acceptor.open(endpoint.protocol());
    acceptor.bind(endpoint);
    acceptor.listen(asio::socket_base::max_listen_connections);
}

void Boids::WebSocketServer::start() {
    if (started || stopping) {
        throw std::logic_error("WebSocket server cannot be started again");
    }
    started = true;
    acceptNext();
}

void Boids::WebSocketServer::stop() {
    if (stopping) {
        return;
    }
    stopping = true;
    beast::error_code error;
    acceptor.close(error);
    while (!sessions.empty()) {
        auto session = sessions.begin()->second;
        session->close("server stopping");
    }
}

bool Boids::WebSocketServer::send(ClientId clientId, std::vector<std::byte> message) {
    const auto it = sessions.find(clientId);
    if (stopping || it == sessions.end()) {
        return false;
    }
    auto session = it->second;
    return session->send(std::move(message));
}

void Boids::WebSocketServer::disconnect(ClientId clientId, const char *reason) {
    const auto it = sessions.find(clientId);
    if (it != sessions.end()) {
        auto session = it->second;
        session->close(reason);
    }
}

uint16_t Boids::WebSocketServer::port() const {
    return acceptor.local_endpoint().port();
}

void Boids::WebSocketServer::acceptNext() {
    acceptor.async_accept([self = shared_from_this()](beast::error_code error, tcp::socket socket) {
        if (self->stopping) {
            return;
        }
        if (error) {
            try {
                std::osyncstream(std::cerr) << "[network-s1] component=websocket event=tcp-accept-failed"
                    << " errorCategory=" << std::quoted(error.category().name()) << " errorValue=" << error.value()
                    << " errorMessage=" << std::quoted(error.message()) << '\n';
            } catch (...) {}
            self->stop();
            return;
        }

        const ClientId clientId = self->nextClientId++;
        auto session = std::make_shared<Session>(std::move(socket), clientId, self);
        self->sessions.emplace(clientId, session);
        session->start();
        self->acceptNext();
    });
}

void Boids::WebSocketServer::removeClient(ClientId clientId, bool wasConnected) {
    sessions.erase(clientId);
    if (wasConnected && onDisconnected) {
        onDisconnected(clientId);
    }
}
