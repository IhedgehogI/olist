import asyncio
import os
import re

import grpc
from fastapi import HTTPException

from . import offer_pb2 as pb
from . import offer_pb2_grpc as rpc
from .api import decide


class Server(rpc.DecisionServicer):
    async def GetOffer(self, request, context):
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", request.uid):
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "uid")
        try:
            return pb.Offer(**(await decide(request.uid)).model_dump(exclude_none=True))
        except HTTPException:
            await context.abort(grpc.StatusCode.UNAVAILABLE, "model")


async def serve():
    server = grpc.aio.server()
    rpc.add_DecisionServicer_to_server(Server(), server)
    server.add_insecure_port(os.getenv("GRPC_BIND", "127.0.0.1:50051"))
    await server.start()
    await server.wait_for_termination()


if __name__ == "__main__":
    asyncio.run(serve())
