from pprint import pprint
from sglang.srt.managers.schedule_batch import Req
from collections import defaultdict

class DLPMHandler:
    def __init__(self, fair_weights=defaultdict(lambda: 1), input_price=1, output_price=2, quantum=1):
        self.deficit_counters = defaultdict(int)
        self.input_price = input_price
        self.output_price = output_price
        self.last_user = None
        self.fair_weights = fair_weights
        self.quantum = quantum
        

    def get_user_requests(self, waiting_queue: list[Req], user_id: str) -> list[Req]:
        return [req for req in waiting_queue if req.user_id == user_id]

    def client_is_backlogged(self, waiting_queue: list[Req], new_request: Req) -> bool:
        return len(self.get_user_requests(waiting_queue, new_request.user_id)) > 0

    def client_is_deficit(self, user_id: str) -> bool:
        return self.deficit_counters[user_id] > 0


    def check_refill(self, waiting_queue: list[Req], request: Req) -> bool:
        user = request.user_id
        if user not in self.deficit_counters:
            self.deficit_counters[user] = 0

        waiting_clients = set(req.user_id for req in waiting_queue)

        if [client for client in waiting_clients if self.deficit_counters[client] > 0]: 
            return
        
        for client, deficit_counter in self.deficit_counters.items():
            if deficit_counter <= 0:
                self.deficit_counters[client] += self.quantum
    
    def update_counter_for_output_tokens(self, batch: list[Req]
    ):
        # batch.group_by { |request| request.client }.each { |client, requests| client.deficit_counter -= w_q * requests.length }
        for request in batch.reqs:
            if request.user_id not in self.deficit_counters:
                self.deficit_counters[request.user_id] = 0
            self.deficit_counters[request.user_id] -= self.output_price * 1

        # print("-----")
        # print("output")
        # print("counters:")
        # pprint(self.counters)
        # print(f"last user: {self.last_user}")
        # print("-----")

    def get_extend_length(self, req: Req, prefix_length: int) -> int:
        return prefix_length - len(req.origin_input_ids)

    def increment_counter_by_input(self, req: Req, prefix_length: int):
        self.deficit_counters[req.user_id] -= self.input_price * self.get_extend_length(req, prefix_length)

        # print("-----")
        # print("input")
        # print("counters:")
        # pprint(self.counters)
        # print("-----")

        return self.deficit_counters