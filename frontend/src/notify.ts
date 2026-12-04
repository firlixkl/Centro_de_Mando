import { notifications } from '@mantine/notifications';

export const notifyOk = (message: string) =>
  notifications.show({ color: 'teal', message });

export const notifyError = (title: string, message: string) =>
  notifications.show({ color: 'red', title, message, autoClose: 8000 });
