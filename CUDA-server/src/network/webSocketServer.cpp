#include "webSocketServer.hpp"

#include <boost/asio/buffer.hpp>
#include <boost/beast/core.hpp>
#include <boost/beast/websocket.hpp>
#include <deque>
#include <iostream>
#include <stdexcept>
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
            if (error || self->closed) {
                self->close();
                return;
            }

            self->connected = true;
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
        if (message.size() > maxMessageBytes || outgoingMessages.size() >= maxQueuedMessages) {
            std::cerr << "Client " << clientId << " exceeded outgoing message limits\n";
            close();
            return false;
        }

        outgoingMessages.push_back(std::move(message));
        if (outgoingMessages.size() == 1) {
            writeNext();
        }
        return true;
    }

    void close() {
        if (closed) {
            return;
        }
        closed = true;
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
        socket.async_read(incomingMessage, [self = shared_from_this()](beast::error_code error, std::size_t) {
            if (error || self->closed) {
                self->close();
                return;
            }

            auto owner = self->server.lock();
            if (!owner || !owner->onMessage || !self->socket.got_binary()) {
                std::cerr << "Client " << self->clientId
                    << " sent an unexpected application message\n";
                self->close();
                return;
            }

            const auto data = self->incomingMessage.data();
            const std::span<const std::byte> message(
                static_cast<const std::byte *>(data.data()), data.size());
            const bool accepted = owner->onMessage(self->clientId, message);
            self->incomingMessage.consume(self->incomingMessage.size());
            if (!accepted || self->closed) {
                self->close();
                return;
            }
            self->readNext();
        });
    }

    void writeNext() {
        socket.async_write(asio::buffer(outgoingMessages.front()),
            [self = shared_from_this()](beast::error_code error, std::size_t) {
                if (error || self->closed) {
                    self->close();
                    return;
                }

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
        session->close();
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

void Boids::WebSocketServer::disconnect(ClientId clientId) {
    const auto it = sessions.find(clientId);
    if (it != sessions.end()) {
        auto session = it->second;
        session->close();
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
            std::cerr << "TCP accept failed: " << error.message() << '\n';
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
