// Benchmark peer: Netty echo (/echo) and fan-out (/room) WebSocket servers, epoll, no TLS, no compression.
package bench;

import io.netty.bootstrap.ServerBootstrap;
import io.netty.channel.*;
import io.netty.channel.epoll.*;
import io.netty.channel.group.*;
import io.netty.channel.socket.SocketChannel;
import io.netty.handler.codec.http.*;
import io.netty.handler.codec.http.websocketx.*;
import io.netty.util.concurrent.GlobalEventExecutor;

public final class Server {
    static final ChannelGroup ROOM = new DefaultChannelGroup(GlobalEventExecutor.INSTANCE);

    public static void main(String[] args) throws Exception {
        int port = args.length > 0 ? Integer.parseInt(args[0]) : 9100;
        int threads = args.length > 1 ? Integer.parseInt(args[1]) : 0;
        EventLoopGroup boss = new EpollEventLoopGroup(1);
        EventLoopGroup work = threads > 0 ? new EpollEventLoopGroup(threads) : new EpollEventLoopGroup();
        ServerBootstrap b = new ServerBootstrap().group(boss, work).channel(EpollServerSocketChannel.class)
            .option(ChannelOption.SO_BACKLOG, 4096)
            .childOption(ChannelOption.TCP_NODELAY, true)
            .childHandler(new ChannelInitializer<SocketChannel>() {
                @Override protected void initChannel(SocketChannel ch) {
                    ch.pipeline().addLast(new HttpServerCodec(), new HttpObjectAggregator(65536), new Router());
                }
            });
        b.bind(port).sync().channel().closeFuture().sync();
    }

    /** Picks the WebSocket path, then hands frames to Echo or Room. */
    static final class Router extends SimpleChannelInboundHandler<FullHttpRequest> {
        @Override protected void channelRead0(ChannelHandlerContext ctx, FullHttpRequest req) {
            String path = req.uri();
            boolean room = path.startsWith("/room");
            WebSocketServerProtocolConfig cfg = WebSocketServerProtocolConfig.newBuilder().websocketPath(room ? "/room" : "/echo")
                .maxFramePayloadLength(16 << 20).checkStartsWith(true).handleCloseFrames(true).build();
            ctx.pipeline().addLast(new WebSocketServerProtocolHandler(cfg));
            ctx.pipeline().addLast(room ? new Room() : new Echo());
            ctx.pipeline().remove(this);
            ctx.fireChannelRead(req.retain());
        }
    }

    static final class Echo extends SimpleChannelInboundHandler<WebSocketFrame> {
        @Override protected void channelRead0(ChannelHandlerContext ctx, WebSocketFrame f) {
            if (f instanceof TextWebSocketFrame || f instanceof BinaryWebSocketFrame) ctx.writeAndFlush(f.retain());
        }
    }

    static final class Room extends SimpleChannelInboundHandler<WebSocketFrame> {
        @Override public void userEventTriggered(ChannelHandlerContext ctx, Object evt) throws Exception {
            if (evt instanceof WebSocketServerProtocolHandler.HandshakeComplete) ROOM.add(ctx.channel());
            super.userEventTriggered(ctx, evt);
        }
        @Override protected void channelRead0(ChannelHandlerContext ctx, WebSocketFrame f) {
            if (f instanceof TextWebSocketFrame t) ROOM.writeAndFlush(new TextWebSocketFrame(t.text()));
        }
    }
}
