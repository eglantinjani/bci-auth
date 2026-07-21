from pylsl import StreamInfo, StreamOutlet, local_clock


class Marker:
    """LSL stream that marks when each beep starts, to align it with the EEG."""
    def __init__(self):
        self.info = StreamInfo('Markers', 'Markers', 1, 0, 'int32', 'myuidw43536')
        self.outlet = StreamOutlet(self.info)

    def send_marker(self, marker):
        """0 = standard beep, 1 = target beep."""
        timestamp = local_clock()
        self.outlet.push_sample([int(marker)], timestamp)
