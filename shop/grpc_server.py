import asyncio
import os
import re

import grpc

from . import offer_pb2 as pb
from . import offer_pb2_grpc as rpc
from .contracts import UID_PATTERN
from .decisions import Decisions, ModelUnavailable


class Server(rpc.DecisionServicer):
    def __init__(self, decisions: Decisions):
        self.decisions = decisions

    async def GetOffer(self, request, context):
        if not re.fullmatch(UID_PATTERN, request.uid):
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "uid")
        try:
            return pb.Offer(**(await self.decisions.get(request.uid)).model_dump(exclude_none=True))
        except ModelUnavailable:
            await context.abort(grpc.StatusCode.UNAVAILABLE, "model")


async def serve():
    server = grpc.aio.server()
    decisions = Decisions.configured()
    rpc.add_DecisionServicer_to_server(Server(decisions), server)
    server.add_insecure_port(os.getenv("GRPC_BIND", "127.0.0.1:50051"))
    await server.start()
    try:
        await server.wait_for_termination()
    finally:
        await decisions.close()


if __name__ == "__main__":
    asyncio.run(serve())
