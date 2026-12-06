#pragma once

#include <boost/asio/io_context.hpp>
#include <boost/asio/ip/tcp.hpp>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <unordered_map>
#include <vector>

namespace Boids {
    class WebSocketServer : public std::enable_shared_from_this<WebSocketServer> {
    public:
        using ClientId = uint64_t;
        using ClientCallback = std::function<void(ClientId)>;
        using MessageCallback = std::function<bool(ClientId, std::span<const std::byte>)>;

        WebSocketServer(boost::asio::io_context &ioContext, const boost::asio::ip::tcp::endpoint &endpoint,
            std::size_t maxQueuedMessages, std::size_t maxMessageBytes,
            ClientCallback onConnected, ClientCallback onDisconnected, MessageCallback onMessage = {});

        void start();
        void stop();
        bool send(ClientId clientId, std::vector<std::byte> message);
        void disconnect(ClientId clientId, const char *reason = "server disconnect");
        uint16_t port() const;

    private:
        class Session;

        void acceptNext();
        void removeClient(ClientId clientId, bool wasConnected);

        boost::asio::ip::tcp::acceptor acceptor;
        std::unordered_map<ClientId, std::shared_ptr<Session>> sessions;
        const std::size_t maxQueuedMessages;
        const std::size_t maxMessageBytes;
        ClientCallback onConnected;
        ClientCallback onDisconnected;
        MessageCallback onMessage;
        ClientId nextClientId = 1;
        bool started = false;
        bool stopping = false;
    };
}
